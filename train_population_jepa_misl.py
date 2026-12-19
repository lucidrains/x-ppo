# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.5",
#   "torch-population>=0.0.4",
#   "x-ppo>=0.1.5",
#   "x-mlps-pytorch>=0.4.0",
#   "SEA-pytorch>=0.0.7",
#   "mean-conc-beta>=0.2.7",
#   "einops>=0.8.0",
#   "gymnasium[box2d]>=1.0.0",
#   "pillow",
#   "numpy",
#   "fire",
# ]
# ///

"""
Population-based x-ppo with a continuously growing VisionSimba JEPA world model,
SEA-pytorch MISL skill diversity, and PopuLoRA dream-screened brood GA.
"""

from __future__ import annotations

import math
import os
import random
import sys
import time
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
if (_REPO_ROOT / 'x_ppo').is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import fire
import gymnasium as gym
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch import Tensor, arange, cat, nn, ones, rand, randn, randn_like, stack, where, zeros
from torch.distributions import Categorical
from torch.nn import Module, ModuleList
from torch.optim import Adam, AdamW

from einops import einsum, rearrange, repeat
from mean_conc_beta import Beta as MeanConcBeta
from torch_population import Population
from x_mlps_pytorch import VisionSimba

from SEA_pytorch import (
    SIGReg,
    SkillClassifier,
    bilinear_contrastive,
    sample_skills,
    sample_truncated_geometric,
)
from x_ppo import calc_gae, clipped_value_loss_fn, ppo_actor_loss

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

BETA_DIST = MeanConcBeta(val_range = (0.0, 1.0))

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def divisible_by(num: int, den: int) -> bool:
    return den > 0 and (num % den) == 0

def l2norm(t: Tensor) -> Tensor:
    return F.normalize(t, dim = -1)

def z_score(t: Tensor, dim: int = -1, eps: float = 1e-8) -> Tensor:
    return (t - t.mean(dim = dim, keepdim = True)) / (t.std(dim = dim, keepdim = True) + eps)

def append_dims(t: Tensor, ndims: int) -> Tensor:
    return t.reshape(*t.shape, *((1,) * ndims))

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def resolve_device(device: str | None = None, pixel_obs: bool = True) -> torch.device:
    if exists(device):
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if pixel_obs and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def init_orthogonal_(m: Module, gain: float = math.sqrt(2.0)):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain = gain)
        if exists(m.bias):
            nn.init.zeros_(m.bias)

def render_frame(env: gym.Env, image_size: int) -> np.ndarray:
    img = Image.fromarray(env.render()).resize((image_size, image_size), Image.BILINEAR)
    return np.transpose(np.asarray(img, dtype = np.uint8), (2, 0, 1)).copy()

def pix_to_float(pix: Tensor, device: torch.device | None = None, gain: float = 2.0) -> Tensor:
    # [f_{t-k+1}, ..., f_t] -> [2*f_t - 1, gain*(f_t - f_{t-1}), ...] so static backgrounds cancel out
    x = (pix.to(device = device, dtype = torch.float32) if exists(device) else pix.float()) / 255.0
    c = x.shape[-3]
    if c >= 6 and (c % 3) == 0:
        frames = x.chunk(c // 3, dim = -3)
        diffs = [(frames[i] - frames[i - 1]) * gain for i in range(len(frames) - 1, 0, -1)]
        return cat([frames[-1] * 2.0 - 1.0, *diffs], dim = -3)
    return x * 2.0 - 1.0

def stack_frames(frames: Tensor, timesteps, k: int) -> Tensor:
    max_i, h, w = frames.shape[0] - 1, frames.shape[2], frames.shape[3]
    return stack([
        frames[[max(0, min(max_i, int(t) - k + 1 + j)) for j in range(k)]].reshape(3 * k, h, w)
        for t in timesteps
    ], dim = 0)

def iter_episode_slices(dones: Tensor):
    for row in range(dones.shape[0]):
        ed = dones[row].clone()
        ed[-1] = True
        start = 0
        for end in torch.where(ed)[0].tolist():
            if end - start + 1 >= 2:
                yield row, start, end
            start = end + 1

def sample_spread_skills(num_skills: int, dim: int, device: torch.device) -> Tensor:
    if num_skills <= dim:
        q, _ = torch.linalg.qr(randn(dim, dim, device = device))
        return q[:num_skills].contiguous()
    return sample_skills(num_skills, dim, device = device)

def repel_skills(skills: Tensor, num_fixed: int = 1, step_size: float = 0.25, steps: int = 6, temp: float = 0.25) -> Tensor:
    if skills.shape[0] <= 1:
        return skills
    skills = skills.clone()
    for _ in range(steps):
        sim = einsum(skills, skills, 'i d, j d -> i j').fill_diagonal_(-1e9)
        push = einsum((sim / temp).softmax(dim = -1), skills, 'i j, j d -> i d')
        skills[num_fixed:] = l2norm(skills - step_size * push)[num_fixed:]
    return skills

# environment spec & pool

@dataclass
class EnvSpec:
    env_id: str
    obs_dim: int
    action_dim: int
    is_discrete: bool
    act_low: np.ndarray | None
    act_high: np.ndarray | None
    pixel_obs: bool = True
    image_size: int = 64
    frame_stack: int = 3
    action_repeat: int = 1

    @property
    def in_channels(self) -> int:
        return 3 * self.frame_stack

    def make_env(self) -> gym.Env:
        return gym.make(self.env_id, render_mode = 'rgb_array' if self.pixel_obs else None)

def make_env_spec(env_id: str, pixel_obs: bool, image_size: int, frame_stack: int, action_repeat: int) -> EnvSpec:
    env = gym.make(env_id)
    is_disc = isinstance(env.action_space, gym.spaces.Discrete)
    spec = EnvSpec(
        env_id = env_id,
        obs_dim = int(env.observation_space.shape[0]),
        action_dim = int(env.action_space.n) if is_disc else int(env.action_space.shape[0]),
        is_discrete = is_disc,
        act_low = None if is_disc else np.asarray(env.action_space.low, dtype = np.float32),
        act_high = None if is_disc else np.asarray(env.action_space.high, dtype = np.float32),
        pixel_obs = pixel_obs,
        image_size = image_size,
        frame_stack = frame_stack,
        action_repeat = max(1, action_repeat),
    )
    env.close()
    return spec

class EnvPool:
    def __init__(self, spec: EnvSpec, num_envs: int):
        self.spec = spec
        self.num_envs = num_envs
        self.envs = [spec.make_env() for _ in range(num_envs)]
        self.stacks = [deque(maxlen = spec.frame_stack) for _ in range(num_envs)]

    def _to_action(self, raw):
        if self.spec.is_discrete:
            return int(raw)
        low, high = self.spec.act_low, self.spec.act_high
        return (low + np.clip(raw, 0.0, 1.0) * (high - low)).astype(np.float32)

    def _reset_one(self, idx: int, seed: int | None = None):
        st = np.asarray(self.envs[idx].reset(seed = seed)[0], dtype = np.float32)
        if not self.spec.pixel_obs:
            return st, None
        fr = render_frame(self.envs[idx], self.spec.image_size)
        self.stacks[idx].clear()
        self.stacks[idx].extend([fr] * self.spec.frame_stack)
        return st, np.concatenate(list(self.stacks[idx]), axis = 0)

    def reset(self, seeds: list[int] | int | None = None):
        states, pix = [], []
        for i in range(self.num_envs):
            s = seeds[i] if isinstance(seeds, list) else (seeds + i if exists(seeds) else None)
            st, stk = self._reset_one(i, seed = s)
            states.append(st)
            if self.spec.pixel_obs:
                pix.append(stk)
        return np.asarray(states, dtype = np.float32), (np.asarray(pix, dtype = np.uint8) if self.spec.pixel_obs else None)

    def step(self, actions: np.ndarray, *, active: np.ndarray | None = None, auto_reset: bool = True) -> dict:
        n, sp = self.num_envs, self.spec
        nxt_st = np.zeros((n, sp.obs_dim), dtype = np.float32)
        fin_st = np.zeros_like(nxt_st)
        nxt_pix = np.zeros((n, sp.in_channels, sp.image_size, sp.image_size), dtype = np.uint8) if sp.pixel_obs else None
        fin_pix = np.zeros_like(nxt_pix) if sp.pixel_obs else None
        fin_fr = np.zeros((n, 3, sp.image_size, sp.image_size), dtype = np.uint8) if sp.pixel_obs else None
        rewards = np.zeros(n, dtype = np.float32)
        terminated = np.zeros(n, dtype = bool)
        truncated = np.zeros(n, dtype = bool)

        for i in (np.flatnonzero(active) if exists(active) else range(n)):
            act = self._to_action(actions[i])
            tot_r, term, trunc, st = 0.0, False, False, None
            for _ in range(sp.action_repeat):
                st, r, term, trunc, _ = self.envs[i].step(act)
                tot_r += float(r)
                if term or trunc:
                    break

            st = np.asarray(st, dtype = np.float32)
            rewards[i], terminated[i], truncated[i] = tot_r, bool(term), bool(trunc)
            fin_st[i] = st

            if sp.pixel_obs:
                fr = render_frame(self.envs[i], sp.image_size)
                self.stacks[i].append(fr)
                fstk = np.concatenate(list(self.stacks[i]), axis = 0)
                fin_pix[i], fin_fr[i] = fstk, fr
                if auto_reset and (term or trunc):
                    nxt_st[i], nxt_pix[i] = self._reset_one(i)
                else:
                    nxt_st[i], nxt_pix[i] = st, fstk
            else:
                done_reset = auto_reset and (term or trunc)
                nxt_st[i] = np.asarray(self.envs[i].reset()[0], dtype = np.float32) if done_reset else st

        return dict(
            next_state = nxt_st, final_state = fin_st,
            next_pix = nxt_pix, final_pix = fin_pix, final_frame = fin_fr,
            reward = rewards, terminated = terminated, truncated = truncated,
        )

    def close(self):
        for env in self.envs:
            env.close()

# running observation normalizer (state mode, float32 for MPS)

class ObsNormalizer(Module):
    def __init__(self, dim: int, min_std: float = 0.01, clip: float = 10.0):
        super().__init__()
        self.dim, self.min_var, self.clip = dim, min_std ** 2, clip
        self.register_buffer('count', torch.tensor(1e-4, dtype = torch.float32))
        self.register_buffer('mean', zeros(dim, dtype = torch.float32))
        self.register_buffer('m2', ones(dim, dtype = torch.float32))

    @torch.no_grad()
    def update(self, x: Tensor):
        if x.numel() == 0:
            return
        flat = x.detach().reshape(-1, self.dim).to(device = self.mean.device, dtype = torch.float32)
        n = flat.shape[0]
        delta = flat.mean(dim = 0) - self.mean
        total = self.count + n
        self.mean.add_(delta * (n / total))
        self.m2.add_(flat.var(dim = 0, unbiased = False) * n + delta.square() * (self.count * n / total))
        self.count.copy_(total)

    def forward(self, x: Tensor) -> Tensor:
        mean = self.mean.to(device = x.device, dtype = x.dtype)
        var = (self.m2 / self.count.clamp(min = 1.0)).clamp(min = self.min_var)
        return ((x - mean) / var.sqrt().to(device = x.device, dtype = x.dtype)).clamp(-self.clip, self.clip)

# continuously growing JEPA forward dynamics world model

class ReZeroBlock(Module):
    """Function-preserving residual block (alpha = 0, zero-init out) for seamless capacity growth."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        self.net.apply(init_orthogonal_)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.alpha = nn.Parameter(zeros(1))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.alpha * self.net(self.norm(x))

class JEPAEncoder(Module):
    def __init__(self, spec: EnvSpec, dim_latent: int, hidden_dim: int):
        super().__init__()
        self.dim_latent, self.hidden_dim = dim_latent, hidden_dim
        if spec.pixel_obs:
            self.stem = VisionSimba(
                dim = 32, channels = spec.in_channels, dim_out = dim_latent, depth = 2,
                image_size = spec.image_size, downsample_factor = 4, coord_conv = True, pool_weight = 'learned',
            )
        else:
            self.stem = nn.Sequential(
                nn.Linear(spec.obs_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, dim_latent),
            )
            self.stem.apply(init_orthogonal_)
            init_orthogonal_(self.stem[-1], gain = 1.0)
        self.blocks = ModuleList([ReZeroBlock(dim_latent, hidden_dim)])

    def add_block(self) -> ReZeroBlock:
        blk = ReZeroBlock(self.dim_latent, self.hidden_dim).to(next(self.parameters()).device)
        self.blocks.append(blk)
        return blk

    def forward(self, x: Tensor) -> Tensor:
        z = self.stem(x)
        for blk in self.blocks:
            z = blk(z)
        return z

class JEPAPredictor(Module):
    def __init__(self, spec: EnvSpec, dim_latent: int, dim_action_embed: int = 16, hidden_dim: int = 128):
        super().__init__()
        self.is_discrete, self.hidden_dim = spec.is_discrete, hidden_dim
        if spec.is_discrete:
            self.action_embed = nn.Embedding(spec.action_dim, dim_action_embed)
            nn.init.normal_(self.action_embed.weight, std = 0.5)
        else:
            self.action_embed = nn.Sequential(nn.Linear(spec.action_dim, dim_action_embed), nn.GELU())
            self.action_embed.apply(init_orthogonal_)

        self.in_proj = nn.Sequential(
            nn.Linear(dim_latent + dim_action_embed, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.in_proj.apply(init_orthogonal_)
        self.blocks = ModuleList([ReZeroBlock(hidden_dim, hidden_dim)])
        self.out_proj = nn.Linear(hidden_dim, dim_latent)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def add_block(self) -> ReZeroBlock:
        blk = ReZeroBlock(self.hidden_dim, self.hidden_dim).to(next(self.parameters()).device)
        self.blocks.append(blk)
        return blk

    def embed_action(self, action: Tensor) -> Tensor:
        return self.action_embed(action.long() if self.is_discrete else action.float())

    def forward(self, z: Tensor, action: Tensor) -> Tensor:
        h = self.in_proj(cat((z, self.embed_action(action)), dim = -1))
        for blk in self.blocks:
            h = blk(h)
        return z + self.out_proj(h)

class GrowingJEPAWorldModel(Module):
    def __init__(
        self,
        spec: EnvSpec,
        *,
        dim_latent: int = 32,
        hidden_dim: int = 128,
        dim_action_embed: int = 16,
        max_blocks: int = 4,
        lookahead_steps: int = 3,
    ):
        super().__init__()
        self.spec = spec
        self.dim_latent = dim_latent
        self.max_blocks = max_blocks
        self.lookahead_steps = lookahead_steps
        self.rollout_discount = 0.85
        self.sigreg_weight = 0.05 if spec.pixel_obs else 0.02
        self.var_floor_weight = 1.0 if spec.pixel_obs else 0.0
        self.anchor_weight = 0.8

        self.obs_norm = ObsNormalizer(spec.obs_dim)
        self.encoder = JEPAEncoder(spec, dim_latent, hidden_dim)
        self.target_encoder = deepcopy(self.encoder).requires_grad_(False)
        self.predictor = JEPAPredictor(spec, dim_latent, dim_action_embed, hidden_dim)
        self.target_predictor = deepcopy(self.predictor).requires_grad_(False)

        # detached reward & continuation heads for dream-screened brood GA
        za_dim = dim_latent + dim_action_embed
        self.reward_head = nn.Sequential(
            nn.Linear(za_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.cont_head = nn.Sequential(
            nn.Linear(za_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.reward_head.apply(init_orthogonal_)
        self.cont_head.apply(init_orthogonal_)

        self.register_buffer('reward_scale', torch.tensor(1.0, dtype = torch.float32))
        self.register_buffer('obs_dec_w', zeros(dim_latent + 1, spec.obs_dim, dtype = torch.float32), persistent = False)
        self.has_obs_decoder = False
        self.sigreg = SIGReg(num_slices = 64, num_knots = 17, t_max = 3.0)

        # canonical probe actions for dynamics-aware policy embeddings
        if spec.is_discrete:
            probes = arange(spec.action_dim, dtype = torch.long)
        else:
            probe_list = [torch.full((spec.action_dim,), 0.5)]
            for d in range(spec.action_dim):
                for val in (0.05, 0.95):
                    p = torch.full((spec.action_dim,), 0.5)
                    p[d] = val
                    probe_list.append(p)
            probes = stack(probe_list, dim = 0)

        self.register_buffer('probe_actions', probes, persistent = False)
        self.num_probe_actions = int(probes.shape[0])

        # accretive anchor bank (fixes O(d) rotational coordinate drift as WM grows)
        self._anchor_obs: Tensor | None = None
        self._anchor_z: Tensor | None = None

    @property
    def num_blocks(self) -> int:
        return len(self.encoder.blocks)

    @property
    def num_anchors(self) -> int:
        return 0 if not exists(self._anchor_obs) else int(self._anchor_obs.shape[0])

    @property
    def policy_embed_dim(self) -> int:
        return self.dim_latent * (1 + self.num_probe_actions)

    def online_parameters(self) -> list[nn.Parameter]:
        return [
            *self.encoder.parameters(),
            *self.predictor.parameters(),
            *self.reward_head.parameters(),
            *self.cont_head.parameters(),
        ]

    def param_groups(self, lr: float, enc_lr_scale: float = 0.35, weight_decay: float = 1e-4):
        pred_params = [*self.predictor.parameters(), *self.reward_head.parameters(), *self.cont_head.parameters()]
        return [
            dict(params = list(self.encoder.parameters()), lr = lr * enc_lr_scale, weight_decay = weight_decay, role = 'encoder'),
            dict(params = pred_params, lr = lr, weight_decay = weight_decay, role = 'predictor'),
        ]

    @torch.no_grad()
    def update_ema(self, tau: float | None = None):
        for o, t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            t.lerp_(o, default(tau, 0.01))
        for o, t in zip(self.predictor.parameters(), self.target_predictor.parameters()):
            t.lerp_(o, default(tau, 0.05))

    def grow_capacity(self, optimizer: AdamW) -> bool:
        if self.num_blocks >= self.max_blocks:
            return False
        for role, online_blk, target_blk in (
            ('encoder', self.encoder.add_block(), self.target_encoder.add_block()),
            ('predictor', self.predictor.add_block(), self.target_predictor.add_block()),
        ):
            target_blk.load_state_dict(online_blk.state_dict())
            target_blk.requires_grad_(False)
            ref = next(g for g in optimizer.param_groups if g.get('role') == role)
            optimizer.add_param_group({**ref, 'params': list(online_blk.parameters())})
        return True

    def _prep(self, obs: Tensor) -> Tensor:
        if self.spec.pixel_obs:
            return pix_to_float(obs) if obs.dtype == torch.uint8 else obs
        return self.obs_norm(obs)

    def encode(self, obs: Tensor, use_ema: bool = False) -> Tensor:
        x = self._prep(obs)
        return self.target_encoder(x) if use_ema else self.encoder(x)

    def rollout_latent(self, z0: Tensor, actions: Tensor) -> Tensor:
        z, outs = z0, []
        for a_t in actions.unbind(dim = 1):
            z = self.predictor(z, a_t)
            outs.append(z)
        return stack(outs, dim = 1)

    def compute_loss(self, obs_seq: Tensor, actions: Tensor, valid_mask: Tensor, rewards: Tensor, terminated: Tensor):
        batch, num_obs = obs_seq.shape[:2]
        horizon, device = num_obs - 1, obs_seq.device
        x = self._prep(obs_seq)

        # online encoder only backprops through start & end frames (3x faster on VisionSimba)
        z_reg = self.encoder(cat((x[:, 0], x[:, -1]), dim = 0))
        z0 = z_reg[:batch]

        with torch.no_grad():
            x_fut = x[:, 1:].reshape(batch * horizon, *x.shape[2:])
            z_tgt = self.target_encoder(x_fut).reshape(batch, horizon, self.dim_latent)

        z_pred = self.rollout_latent(z0, actions)
        step_err = F.smooth_l1_loss(z_pred, z_tgt, reduction = 'none').mean(dim = -1)
        discounts = self.rollout_discount ** arange(horizon, device = device, dtype = step_err.dtype)
        weights = valid_mask.to(step_err.dtype) * discounts
        per_sample_err = (step_err * weights).sum(dim = -1) / weights.sum(dim = -1).clamp(min = 1e-6)
        pred_loss = per_sample_err.mean()

        # detached reward & continuation heads (zero gradient drift into JEPA latents)
        vf = valid_mask.to(step_err.dtype)
        vsum = vf.sum().clamp(min = 1.0)
        with torch.no_grad():
            self.reward_scale.lerp_(((rewards.abs() * vf).sum() / vsum).clamp(min = 0.5), 0.05)
            z_in = cat((z0.detach().unsqueeze(1), z_tgt[:, :-1]), dim = 1)
            za = cat((z_in, self.target_predictor.embed_action(actions).detach()), dim = -1)

        r_tgt = rewards / self.reward_scale.clamp(min = 0.5)
        r_loss = (F.smooth_l1_loss(self.reward_head(za).squeeze(-1), r_tgt, reduction = 'none') * vf).sum() / vsum
        c_tgt = 1.0 - terminated.to(step_err.dtype)
        c_loss = (F.binary_cross_entropy_with_logits(self.cont_head(za).squeeze(-1), c_tgt, reduction = 'none') * vf).sum() / vsum

        # accretive anchor distillation (pins latent basis against O(d) rotational drift)
        anchor_loss = z0.new_zeros(())
        if self.anchor_weight > 0.0 and self.num_anchors >= self.dim_latent:
            k = min(64 if self.spec.pixel_obs else 128, self.num_anchors)
            idx = torch.randperm(self.num_anchors)[:k]
            anchor_loss = F.mse_loss(self.encode(self._anchor_obs[idx].to(device)), self._anchor_z[idx].to(device))

        # SIGReg + variance floor (prevents z = 0 saddle collapse on sparse pixel frames)
        reg_loss = self.sigreg(z_reg)
        var_loss = F.relu(1.0 - (z_reg.var(dim = 0, unbiased = False) + 1e-4).sqrt()).square().mean()

        total = (
            pred_loss
            + 0.5 * (r_loss + c_loss)
            + self.sigreg_weight * reg_loss
            + self.var_floor_weight * var_loss
            + self.anchor_weight * anchor_loss
        )
        return total, per_sample_err.detach(), float(pred_loss.detach().item())

    @torch.no_grad()
    def update_anchors(self, obs_cand: Tensor, *, num: int = 64, max_anchors: int = 512, reset: bool = False) -> int:
        if reset and obs_cand.shape[0] < self.dim_latent:
            return 0
        cap = num if reset else min(num, max_anchors - self.num_anchors)
        k = min(cap, obs_cand.shape[0])
        if k <= 0:
            return 0

        dev = next(self.encoder.parameters()).device
        new_obs = obs_cand[torch.randperm(obs_cand.shape[0])[:k]].detach().cpu().clone()
        new_z = cat([self.encode(new_obs[i : i + 64].to(dev), use_ema = True).cpu() for i in range(0, k, 64)], dim = 0)

        if reset or self.num_anchors == 0:
            self._anchor_obs, self._anchor_z = new_obs, new_z
        else:
            self._anchor_obs = cat((self._anchor_obs, new_obs), dim = 0)
            self._anchor_z = cat((self._anchor_z, new_z), dim = 0)
        return int(k)

    @torch.no_grad()
    def predict_reward_cont(self, z: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        za = cat((z, self.target_predictor.embed_action(action)), dim = -1)
        rew = self.reward_head(za).squeeze(-1) * self.reward_scale.clamp(min = 0.5)
        cont = self.cont_head(za).squeeze(-1).sigmoid()
        return rew, cont

    @torch.no_grad()
    def fit_obs_decoder(self, raw_states: Tensor):
        if self.spec.pixel_obs or raw_states.shape[0] < self.dim_latent + 4:
            return
        dev = next(self.encoder.parameters()).device
        st = raw_states.to(dev)
        z, target = self.encode(st, use_ema = True).double().cpu(), self.obs_norm(st).double().cpu()
        design = cat((z, ones(z.shape[0], 1, dtype = torch.float64)), dim = -1)
        reg = torch.eye(self.dim_latent + 1, dtype = torch.float64)
        reg[-1, -1] = 0.0
        self.obs_dec_w.copy_(torch.linalg.solve(design.T @ design + reg, design.T @ target).float().to(dev))
        self.has_obs_decoder = True

    @torch.no_grad()
    def decode_obs_norm(self, z: Tensor) -> Tensor:
        zf = z.reshape(-1, self.dim_latent)
        aug = cat((zf, ones(zf.shape[0], 1, device = z.device, dtype = z.dtype)), dim = -1)
        return (aug @ self.obs_dec_w).reshape(*z.shape[:-1], self.spec.obs_dim)

    @torch.no_grad()
    def embed_from_latent(self, z: Tensor) -> Tensor:
        lead, zf = z.shape[:-1], z.reshape(-1, self.dim_latent)
        n, k = zf.shape[0], self.num_probe_actions
        z_rep = repeat(zf, 'n d -> (n k) d', k = k)
        if self.spec.is_discrete:
            probe_a = repeat(self.probe_actions, 'k -> (n k)', n = n)
        else:
            probe_a = repeat(self.probe_actions, 'k a -> (n k) a', n = n)

        z_fut = z_rep
        for _ in range(self.lookahead_steps):
            z_fut = self.target_predictor(z_fut, probe_a)

        deltas = rearrange(z_fut - z_rep, '(n k) d -> n (k d)', n = n, k = k)
        return cat((zf, deltas), dim = -1).reshape(*lead, self.policy_embed_dim)

    @torch.no_grad()
    def embed_for_policy(self, obs: Tensor) -> Tensor:
        tail = 3 if self.spec.pixel_obs else 1
        z = self.encode(obs.reshape(-1, *obs.shape[-tail:]), use_ema = True).reshape(*obs.shape[:-tail], self.dim_latent)
        return self.embed_from_latent(z)

# pooled cultivated experience archive

@dataclass
class Episode:
    states: Tensor
    frames: Tensor | None
    actions: Tensor
    rewards: Tensor
    terminated: Tensor
    ep_return: float
    novelty: float
    surprise: float

class CultivatedArchive:
    def __init__(self, spec: EnvSpec, max_episodes: int = 1024):
        self.spec = spec
        self.max_episodes = max_episodes
        self.episodes: list[Episode] = []
        self._s_sum, self._s_sq, self._s_cnt = np.zeros(spec.obs_dim), np.zeros(spec.obs_dim), 0

    def __len__(self) -> int:
        return len(self.episodes)

    def _novelty(self, st_np: np.ndarray, fr: Tensor | None) -> float:
        if self.spec.pixel_obs and exists(fr):
            f = fr.float() / 255.0
            motion = (f[1:] - f[:-1]).abs().mean().item()
            spread = (f - f.mean(0, keepdim = True)).abs().mean().item()
            return max(0.01, 5.0 * (motion + spread))
        if self._s_cnt < 64:
            return 1.0
        mu = self._s_sum / self._s_cnt
        z = (st_np - mu) / np.sqrt(np.maximum(self._s_sq / self._s_cnt - mu ** 2, 1e-4))
        return max(0.05, float(np.linalg.norm(z, axis = -1).mean() + z.std(axis = 0).mean()))

    def _scores(self, include_elite: bool = False) -> np.ndarray:
        surp = np.array([e.surprise for e in self.episodes], dtype = np.float64)
        nov = np.array([e.novelty for e in self.episodes], dtype = np.float64)
        score = surp / max(surp.mean(), 1e-6) + 0.35 * nov / max(nov.mean(), 1e-6)
        if include_elite:
            rets = np.array([e.ep_return for e in self.episodes], dtype = np.float64)
            if rets.std() > 1e-6:
                score = score + 0.8 * (np.argsort(np.argsort(rets)) / max(1, len(rets) - 1)) ** 2
        return np.maximum(score, 1e-4)

    def add_episode(self, states: Tensor, actions: Tensor, rewards: Tensor, terminated: Tensor, frames: Tensor | None = None):
        if actions.shape[0] < 2:
            return
        st = states.detach().cpu().float()
        fr = frames.detach().cpu().to(torch.uint8) if exists(frames) else None
        act = actions.detach().cpu().long() if self.spec.is_discrete else actions.detach().cpu().float()
        rew, term = rewards.detach().cpu().float(), terminated.detach().cpu().bool()

        st_np = st.numpy()
        nov = self._novelty(st_np, fr)
        if not self.spec.pixel_obs:
            self._s_sum += st_np.sum(axis = 0)
            self._s_sq += (st_np ** 2).sum(axis = 0)
            self._s_cnt += st_np.shape[0]

        recent = [e.surprise for e in self.episodes[-64:]]
        init_surp = max(0.25, float(np.median(recent)) * 1.5) if recent else 1.0
        ep = Episode(st, fr, act, rew, term, float(rew.sum().item()), nov, init_surp)

        if len(self.episodes) >= self.max_episodes:
            k_low = max(1, len(self.episodes) // 5)
            evict = int(np.argpartition(self._scores(include_elite = True), k_low)[:k_low][np.random.randint(0, k_low)])
            self.episodes[evict] = ep
        else:
            self.episodes.append(ep)

    def add_rollout(
        self,
        states: Tensor,
        next_states: Tensor,
        actions: Tensor,
        rewards: Tensor,
        terminated: Tensor,
        dones: Tensor,
        frames: Tensor | None = None,
        next_frames: Tensor | None = None,
    ):
        st_c, nst_c = states.detach().cpu(), next_states.detach().cpu()
        act_c, rew_c = actions.detach().cpu(), rewards.detach().cpu()
        term_c, done_c = terminated.detach().cpu().bool(), dones.detach().cpu().bool()
        fr_c = frames.detach().cpu().to(torch.uint8) if exists(frames) else None
        nfr_c = next_frames.detach().cpu().to(torch.uint8) if exists(next_frames) else None

        for row, start, end in iter_episode_slices(done_c):
            seg_st = cat((st_c[row, start : end + 1], nst_c[row, end : end + 1]), dim = 0)
            seg_fr = cat((fr_c[row, start : end + 1], nfr_c[row, end : end + 1]), dim = 0) if exists(fr_c) else None
            self.add_episode(
                seg_st, act_c[row, start : end + 1], rew_c[row, start : end + 1],
                term_c[row, start : end + 1], frames = seg_fr,
            )

    def sample_sequences(self, batch_size: int, horizon: int, device: torch.device):
        n, sp = len(self.episodes), self.spec
        lens = np.array([e.actions.shape[0] for e in self.episodes], dtype = np.float64)
        p_unif = lens / lens.sum()

        if n >= 4:
            n_prio = batch_size // 2
            p_prio = (self._scores() ** 0.7) * np.sqrt(lens)
            p_prio /= p_prio.sum()
            ep_idx = np.concatenate((
                np.random.choice(n, batch_size - n_prio, True, p_unif),
                np.random.choice(n, n_prio, True, p_prio),
            ))
        else:
            ep_idx = np.random.choice(n, batch_size, True, p_unif)

        if sp.pixel_obs:
            obs_b = zeros(batch_size, horizon + 1, sp.in_channels, sp.image_size, sp.image_size, dtype = torch.uint8)
        else:
            obs_b = zeros(batch_size, horizon + 1, sp.obs_dim)

        act_b = zeros(batch_size, horizon, dtype = torch.long) if sp.is_discrete else zeros(batch_size, horizon, sp.action_dim)
        rew_b = zeros(batch_size, horizon)
        term_b = zeros(batch_size, horizon, dtype = torch.bool)
        mask_b = zeros(batch_size, horizon, dtype = torch.bool)

        for b, ei in enumerate(ep_idx):
            ep = self.episodes[int(ei)]
            ep_len = ep.actions.shape[0]
            t0 = np.random.randint(0, max(0, ep_len - horizon) + 1)
            span = min(horizon, ep_len - t0)
            if sp.pixel_obs:
                obs_b[b] = stack_frames(ep.frames, [min(t0 + h, t0 + span) for h in range(horizon + 1)], sp.frame_stack)
            else:
                obs_b[b, : span + 1] = ep.states[t0 : t0 + span + 1]
                if span < horizon:
                    obs_b[b, span + 1 :] = ep.states[t0 + span]
            act_b[b, :span] = ep.actions[t0 : t0 + span]
            rew_b[b, :span] = ep.rewards[t0 : t0 + span]
            term_b[b, :span] = ep.terminated[t0 : t0 + span]
            mask_b[b, :span] = True

        obs_dev = pix_to_float(obs_b, device) if sp.pixel_obs else obs_b.to(device)
        return obs_dev, act_b.to(device), rew_b.to(device), term_b.to(device), mask_b.to(device), ep_idx

    def sample_obs(self, num_samples: int = 64, recent_window: int = 256) -> Tensor:
        pool, sp = self.episodes[-recent_window:], self.spec
        pts = []
        for i, ei in enumerate(np.random.randint(0, len(pool), size = num_samples)):
            ep = pool[int(ei)]
            t = 0 if (i % 4 == 0) else int(np.random.randint(0, max(1, ep.actions.shape[0])))
            pts.append(stack_frames(ep.frames, [t], sp.frame_stack) if sp.pixel_obs else ep.states[t : t + 1])
        return cat(pts, dim = 0)

    def sample_mastered_obs(self, num_samples: int = 256) -> Tensor:
        sp = self.spec
        surp = np.array([e.surprise for e in self.episodes], dtype = np.float64)
        half = max(1, len(self.episodes) // 2)
        low_idx = np.argpartition(surp, half - 1)[:half]
        chosen = np.random.choice(low_idx, size = min(num_samples, len(low_idx)), replace = False)
        per_ep = max(1, math.ceil(num_samples / len(chosen)))
        pts = []
        for ei in chosen:
            ep = self.episodes[int(ei)]
            ts = np.random.randint(0, ep.states.shape[0], size = min(per_ep, ep.states.shape[0]))
            pts.append(stack_frames(ep.frames, ts, sp.frame_stack) if sp.pixel_obs else ep.states[ts])
        return cat(pts, dim = 0)[:num_samples]

    def update_surprises(self, ep_indices: np.ndarray, errors: Tensor, ema: float = 0.4):
        for idx, err in zip(ep_indices.tolist(), errors.detach().cpu().tolist()):
            if 0 <= idx < len(self.episodes):
                self.episodes[idx].surprise = (1.0 - ema) * self.episodes[idx].surprise + ema * float(err)

# MISL skill diversity (SEA-pytorch)

class PopulationMISL(Module):
    def __init__(self, spec: EnvSpec, *, state_compressor, compressor_dim: int | None, skill_dim: int, total_steps: int, discount: float):
        super().__init__()
        self.spec = spec
        self.skill_dim, self.discount = skill_dim, discount

        if spec.pixel_obs and not exists(state_compressor):
            encoder = VisionSimba(
                dim = 24, channels = spec.in_channels, dim_out = skill_dim, depth = 1,
                image_size = spec.image_size, downsample_factor = 4, coord_conv = True, pool_weight = 'learned',
            )
            noise_std = 0.01
        else:
            in_dim = default(compressor_dim, spec.obs_dim)
            encoder = nn.Sequential(
                nn.Linear(in_dim, 128), nn.LayerNorm(128), nn.GELU(),
                nn.Linear(128, 128), nn.LayerNorm(128), nn.GELU(),
                nn.Linear(128, skill_dim),
            )
            encoder.apply(init_orthogonal_)
            init_orthogonal_(encoder[-1], gain = 0.5)
            noise_std = 0.02

        self.classifier = SkillClassifier(
            state_encoder = encoder, total_steps = max(1, total_steps), anneal_fracs = (0.35, 0.95),
            temperature = 0.25, noise_std = noise_std, num_samples = 256,
            sigreg_weight = 0.03, sigreg_scale = 0.5,
            state_compressor = state_compressor, detach_state_compressor = True,
        )
        self.optimizer = Adam(self.classifier.parameters(), lr = 1e-3, weight_decay = 1e-4)
        self.episodes: deque[tuple[Tensor, Tensor]] = deque(maxlen = 256)

    @property
    def device(self) -> torch.device:
        return next(self.classifier.parameters()).device

    @torch.no_grad()
    def add_rollout(self, obs_seq: Tensor, next_obs_seq: Tensor, dones: Tensor, skills: Tensor):
        obs_c, next_c = obs_seq.detach().cpu(), next_obs_seq.detach().cpu()
        done_c, sk_c = dones.detach().cpu().bool(), skills.detach().cpu().float()
        for row, start, end in iter_episode_slices(done_c):
            self.episodes.append((cat((obs_c[row, start : end + 1], next_c[row, end : end + 1]), dim = 0), sk_c[row]))

    def update(self, pop_skills: Tensor, num_steps: int = 16, batch_size: int = 128) -> float:
        if len(self.episodes) < 4:
            return 0.0
        self.classifier.train()
        eps = list(self.episodes)
        ep_lens = torch.tensor([tr.shape[0] - 1 for tr, _ in eps], dtype = torch.long)
        pop_sk = pop_skills.detach().to(self.device)
        mb = min(batch_size, 64) if self.spec.pixel_obs else batch_size
        tot_acc = 0.0

        for _ in range(num_steps):
            ids = torch.multinomial(ep_lens.float(), mb, replacement = True)
            lens = ep_lens[ids]
            anchors = (rand(mb) * lens.float()).long().minimum(lens - 1)
            deltas = sample_truncated_geometric(lens - anchors, self.discount)
            chosen = [eps[i] for i in ids.tolist()]

            if self.spec.pixel_obs:
                k = self.spec.frame_stack
                s_u8 = cat([stack_frames(tr, [a], k) for (tr, _), a in zip(chosen, anchors.tolist())])
                f_u8 = cat([stack_frames(tr, [a + d], k) for (tr, _), a, d in zip(chosen, anchors.tolist(), deltas.tolist())])
                s, f = pix_to_float(s_u8, self.device), pix_to_float(f_u8, self.device)
            else:
                s = stack([tr[a] for (tr, _), a in zip(chosen, anchors.tolist())]).to(self.device)
                f = stack([tr[a + d] for (tr, _), a, d in zip(chosen, anchors.tolist(), deltas.tolist())]).to(self.device)
            sk = stack([z for _, z in chosen]).to(self.device)

            e_a = self.classifier.encode_state(s, add_noise = True)
            e_f = self.classifier.encode_state(f, add_noise = True)
            pos = bilinear_contrastive(e_a, e_f, sk, temperature = self.classifier.temperature, return_loss = False)
            negs = cat((pop_sk, sample_skills(64, self.skill_dim, device = self.device)), dim = 0)
            neg = einsum(e_f - e_a, negs, 'b d, k d -> b k') / self.classifier.temperature
            neg = neg.masked_fill(einsum(sk, negs, 'b d, k d -> b k') > 0.95, -1e9)
            logits = cat((rearrange(pos, 'b -> b 1'), neg), dim = -1)
            loss = F.cross_entropy(logits, zeros(mb, dtype = torch.long, device = self.device))

            if exists(self.classifier.sigreg):
                ca = self.classifier.encode_state(s, add_noise = False)
                cf = self.classifier.encode_state(f, add_noise = False)
                loss = loss + self.classifier.sigreg_weight * self.classifier.sigreg(cat((ca, cf), dim = 0) / self.classifier.sigreg_scale)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.classifier.parameters(), 1.0)
            self.optimizer.step()
            tot_acc += float((logits[:, : pop_sk.shape[0] + 1].argmax(dim = -1) == 0).float().mean().item())

        return tot_acc / num_steps

    @torch.no_grad()
    def reward(self, obs: Tensor, next_obs: Tensor, skills: Tensor) -> Tensor:
        self.classifier.eval()
        tail = 3 if self.spec.pixel_obs else 1
        lead = obs.shape[:-tail]
        z = repeat(skills.float(), 'b d -> b t d', t = lead[1]) if (len(lead) == 2 and skills.ndim == 2) else skills.float()
        fo = obs.reshape(-1, *obs.shape[-tail:])
        fn = next_obs.reshape(-1, *next_obs.shape[-tail:])
        fz = z.reshape(-1, self.skill_dim).to(self.device)

        if self.spec.pixel_obs and fo.dtype == torch.uint8:
            fo, fn = pix_to_float(fo, self.device), pix_to_float(fn, self.device)
        else:
            fo, fn = fo.to(self.device, dtype = torch.float32), fn.to(self.device, dtype = torch.float32)

        lam = self.classifier.partition_weight * 0.25
        chunk = 256 if self.spec.pixel_obs else fo.shape[0]
        return cat([
            self.classifier.reward(fo[i : i + chunk], fn[i : i + chunk], fz[i : i + chunk], partition_weight = lam, increment_step = False)
            for i in range(0, fo.shape[0], chunk)
        ], dim = 0).reshape(*lead)

# actor-critic & vectorized policy helpers

def MLP(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, out_dim),
    )

class WorldModelActorCritic(Module):
    def __init__(self, spec: EnvSpec, *, wm_embed_dim: int, policy_input: str, hidden_dim: int, skill_dim: int, num_critics: int):
        super().__init__()
        assert policy_input in ('wm_only', 'concat', 'obs_only')
        self.pixel_obs, self.skill_dim, self.num_critics = spec.pixel_obs, skill_dim, num_critics
        self.use_obs = policy_input in ('concat', 'obs_only')
        self.use_wm = policy_input in ('concat', 'wm_only') and wm_embed_dim > 0

        if self.use_obs and spec.pixel_obs:
            self.obs_vision = VisionSimba(
                dim = 32, channels = spec.in_channels, dim_out = hidden_dim, depth = 2,
                image_size = spec.image_size, downsample_factor = 4, coord_conv = True, pool_weight = 'learned',
            )
            obs_feat = hidden_dim
        else:
            self.obs_vision = None
            obs_feat = spec.obs_dim if self.use_obs else 0

        if self.use_wm:
            wm_feat = hidden_dim if policy_input == 'wm_only' else (hidden_dim // 2)
            self.wm_norm = nn.LayerNorm(wm_embed_dim)
            self.wm_proj = nn.Sequential(nn.Linear(wm_embed_dim, wm_feat), nn.Tanh())
            self.wm_proj.apply(init_orthogonal_)
            self.wm_scale = nn.Parameter(torch.full((1,), 0.1)) if policy_input == 'concat' else None
        else:
            self.wm_norm = self.wm_proj = self.wm_scale = None
            wm_feat = 0

        in_dim = obs_feat + wm_feat + skill_dim
        act_out = spec.action_dim if spec.is_discrete else spec.action_dim * 2
        self.actor = MLP(in_dim, hidden_dim, act_out)
        self.critic = MLP(in_dim, hidden_dim, num_critics)
        self.actor.apply(init_orthogonal_)
        self.critic.apply(init_orthogonal_)
        init_orthogonal_(self.actor[-1], gain = 0.01)
        init_orthogonal_(self.critic[-1], gain = 1.0)

        if skill_dim > 0:
            with torch.no_grad():
                self.actor[0].weight[:, -skill_dim:].zero_()
                self.critic[0].weight[:, -skill_dim:].zero_()

    def forward(self, obs: Tensor | None = None, wm_embed: Tensor | None = None, skill: Tensor | None = None) -> tuple[Tensor, Tensor]:
        parts = []
        if self.use_obs:
            parts.append(self.obs_vision(obs) if self.pixel_obs else obs)
        if self.use_wm:
            h = self.wm_proj(self.wm_norm(wm_embed))
            parts.append(h * self.wm_scale if exists(self.wm_scale) else h)
        if self.skill_dim > 0:
            parts.append(skill if exists(skill) else parts[0].new_zeros((*parts[0].shape[:-1], self.skill_dim)))

        feat = cat(parts, dim = -1) if len(parts) > 1 else parts[0]
        vals = self.critic(feat)
        return self.actor(feat), (vals.squeeze(-1) if self.num_critics == 1 else vals)

def action_dist(out: Tensor, is_discrete: bool):
    return Categorical(logits = out) if is_discrete else BETA_DIST(rearrange(out, '... (a two) -> ... a two', two = 2))

def greedy_action(out: Tensor, is_discrete: bool) -> Tensor:
    return out.argmax(dim = -1) if is_discrete else action_dist(out, is_discrete = False).mean

def reduce_action_dim(t: Tensor, is_discrete: bool) -> Tensor:
    return t if is_discrete else t.sum(dim = -1)

def forward_pop(pop: Population, obs, wm_embed, skills, *, num_agents: int, envs_per_agent: int | None = None):
    if not pop.is_population:
        return pop(obs, wm_embed, skills)
    if exists(envs_per_agent):
        def split(t):
            return t.reshape(num_agents, envs_per_agent, *t.shape[1:]) if exists(t) else None
        out, vals = pop(split(obs), split(wm_embed), split(skills), per_individual = True)
        return rearrange(out, 'm e a -> (m e) a'), rearrange(vals, 'm e ... -> (m e) ...')
    return pop(obs, wm_embed, skills, per_individual = True)

def encode_inputs(states_np: np.ndarray, pix_np: np.ndarray | None, wm: GrowingJEPAWorldModel, *, need_obs: bool, use_wm: bool, device: torch.device):
    if wm.spec.pixel_obs:
        pix_u8 = torch.from_numpy(pix_np.copy())
        pix_f = pix_to_float(pix_u8, device)
        return (pix_f if need_obs else None), (wm.embed_for_policy(pix_f) if use_wm else None), pix_u8
    states = torch.from_numpy(states_np).to(device)
    return (wm.obs_norm(states) if need_obs else None), (wm.embed_for_policy(states) if use_wm else None), None

# PopuLoRA GA: extrapolative crossover (X4) + relative-std full_gaussian (M4) + dream-screened brood

@torch.no_grad()
def mutate_full_gaussian_(pop: Population, slots: Tensor, epsilon: float):
    if epsilon <= 0.0 or slots.numel() == 0:
        return
    for w in pop.params_dict.values():
        ws = w[slots]
        if ws.ndim >= 3:
            std = ws.std(dim = tuple(range(1, ws.ndim)), keepdim = True, correction = int(ws[0].numel() > 1))
            fallback = ws.shape[-1] ** -0.5
        elif ws.ndim == 2:
            std = ws.std(dim = 1, keepdim = True, correction = int(ws.shape[1] > 1))
            fallback = 0.01
        else:
            std, fallback = ws.new_zeros(()), 0.01
        scale = where(std > 1e-6, std, torch.full_like(std, fallback))
        ws.add_(epsilon * scale * randn_like(ws))

@torch.no_grad()
def extrapolate_and_mutate_(
    dst: Population,
    src: Population,
    slots: Tensor,
    worst: Tensor,
    best: Tensor,
    *,
    eta_range: tuple[float, float],
    mutation_eps: float,
):
    eta = torch.empty(slots.numel(), device = slots.device).uniform_(*eta_range)
    for k, w_dst in dst.params_dict.items():
        w_src = src.params_dict[k]
        w_dst[slots] = w_src[worst].lerp(w_src[best], append_dims(eta, w_dst.ndim - 1))
    mutate_full_gaussian_(dst, slots, mutation_eps)

@torch.no_grad()
def dream_score_brood(
    candidates: Population,
    elite: Module,
    wm: GrowingJEPAWorldModel,
    z0: Tensor,
    *,
    horizon: int,
    gamma: float,
    policy_input: str,
    skills: Tensor | None,
) -> Tensor:
    m, n0, dev = candidates.pop_size, z0.shape[0], z0.device
    need_obs = policy_input == 'concat' and (not wm.spec.pixel_obs) and wm.has_obs_decoder

    z = repeat(z0, 'n d -> m n d', m = m).clone()
    disc, total_r = ones(m, n0, device = dev), zeros(m, n0, device = dev)
    sk = repeat(skills, 'm d -> m n d', n = n0) if exists(skills) else None

    for _ in range(horizon):
        obs_hat = wm.decode_obs_norm(z) if need_obs else None
        ao, _ = candidates(obs_hat, wm.embed_from_latent(z), sk, per_individual = True)
        act = greedy_action(ao, wm.spec.is_discrete)
        zf = rearrange(z, 'm n d -> (m n) d')
        af = act.reshape(m * n0) if wm.spec.is_discrete else act.reshape(m * n0, wm.spec.action_dim)
        r_hat, c_hat = wm.predict_reward_cont(zf, af)
        total_r = total_r + disc * rearrange(r_hat, '(m n) -> m n', m = m)
        disc = disc * gamma * rearrange(c_hat, '(m n) -> m n', m = m)
        z = rearrange(wm.target_predictor(zf, af), '(m n) d -> m n d', m = m)

    _, v_end = elite(
        wm.decode_obs_norm(z).reshape(m * n0, wm.spec.obs_dim) if need_obs else None,
        wm.embed_from_latent(z).reshape(m * n0, wm.policy_embed_dim),
        sk.reshape(m * n0, -1) if exists(sk) else None,
    )
    v_end = v_end[..., 0] if v_end.ndim > 1 else v_end
    return (total_r + disc * rearrange(v_end, '(m n) -> m n', m = m)).mean(dim = -1)

def evolve_population_(
    pop: Population,
    optimizer,
    fitness: Tensor,
    *,
    elite_count: int,
    mutation_eps: float = 0.05,
    brood_size: int = 16,
    dream_horizon: int = 12,
    gamma: float = 0.99,
    wm: GrowingJEPAWorldModel | None = None,
    archive: CultivatedArchive | None = None,
    policy_input: str = 'wm_only',
    eta_range: tuple[float, float] = (1.0, 1.5),
):
    if not pop.is_population or pop.pop_size < 2:
        return

    dev = fitness.device
    order = fitness.argsort(descending = True)
    pop.keep(order)
    sorted_fit = fitness[order]

    e = max(1, min(elite_count, pop.pop_size - 1))
    num_surv = max(e, min(pop.pop_size - 1, pop.pop_size // 2))
    survivors, children = arange(num_surv, device = dev), arange(num_surv, pop.pop_size, device = dev)
    num_off = children.numel()

    # tournament parent pairs ordered (worse, better) for extrapolative crossover
    t_sz = min(3, num_surv)
    cont = randn(num_off, num_surv, device = dev).topk(t_sz, dim = -1, sorted = False).indices
    t_fit = sorted_fit[:num_surv][cont]
    if t_sz < 2:
        sel = t_fit.argmax(dim = -1, keepdim = True).expand(num_off, 2)
    else:
        sel = t_fit.topk(2, dim = -1, largest = True, sorted = False).indices
    parents = survivors[cont.gather(-1, sel)]
    parents = parents.gather(-1, sorted_fit[parents].argsort(dim = -1))
    p_worst, p_best = parents[:, 0], parents[:, 1]

    can_dream = (
        brood_size > 1 and exists(wm) and exists(archive) and len(archive) >= 4
        and policy_input != 'obs_only'
        and (wm.spec.pixel_obs or policy_input == 'wm_only' or wm.has_obs_decoder)
    )

    with torch.no_grad():
        if can_dream:
            num_cand = num_off * brood_size
            brood = Population(pop[0], pop_size = num_cand, init = 'clone')
            pw_rep, pb_rep = p_worst.repeat_interleave(brood_size), p_best.repeat_interleave(brood_size)
            extrapolate_and_mutate_(
                brood, pop, arange(num_cand, device = dev), pw_rep, pb_rep,
                eta_range = eta_range, mutation_eps = mutation_eps,
            )

            z0 = wm.encode(archive.sample_obs(64).to(dev), use_ema = True)
            bsk = pop.tracked('skill')[pb_rep] if pop.template.skill_dim > 0 else None
            scores = dream_score_brood(
                brood, pop[0], wm, z0,
                horizon = dream_horizon, gamma = gamma, policy_input = policy_input, skills = bsk,
            )
            winners = arange(num_off, device = dev) * brood_size + scores.reshape(num_off, brood_size).argmax(dim = -1)

            for k, w_pop in pop.params_dict.items():
                w_pop[children] = brood.params_dict[k][winners]
        else:
            extrapolate_and_mutate_(
                pop, pop, children, p_worst, p_best,
                eta_range = eta_range, mutation_eps = mutation_eps,
            )

    optimizer.reset(members = children.tolist())

    if pop.template.skill_dim > 0:
        sk = pop.tracked('skill').clone()
        sk[children] = l2norm(0.5 * sk[p_best] + 0.5 * sample_skills(num_off, pop.template.skill_dim, device = dev))
        pop.track_('skill', repel_skills(sk, num_fixed = min(1, e)))

# training & evaluation routines

def train_world_model(
    wm: GrowingJEPAWorldModel,
    optimizer: AdamW,
    archive: CultivatedArchive,
    *,
    steps: int,
    batch_size: int,
    horizon: int,
    device: torch.device,
    ema_tau: float | None = None,
) -> float:
    wm.train()
    total_pred = 0.0
    for _ in range(steps):
        obs_seq, acts, rews, terms, mask, eids = archive.sample_sequences(batch_size, horizon, device)
        loss, err, pred_loss = wm.compute_loss(obs_seq, acts, mask, rews, terms)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(wm.online_parameters(), 5.0)
        optimizer.step()
        wm.update_ema(tau = ema_tau)
        archive.update_surprises(eids, err)
        total_pred += pred_loss
    return total_pred / max(1, steps)

def ppo_update(
    pop: Population,
    opt,
    *,
    obs: Tensor | None,
    wm_embed: Tensor | None,
    actions: Tensor,
    old_log_probs: Tensor,
    values: Tensor,
    rewards: Tensor,
    dones: Tensor,
    boot: Tensor,
    next_values: Tensor,
    spec: EnvSpec,
    need_obs: bool,
    pop_size: int,
    pop_skills: Tensor | None,
    member_misl_w: Tensor | None,
    gamma: float,
    gae_lambda: float,
    eps_clip: float,
    value_clip: float,
    k_epochs: int,
    minibatch_size: int,
    value_coef: float,
    entropy_coef: float,
    max_grad_norm: float | None,
    device: torch.device,
):
    misl_active = exists(pop_skills)
    is_pop = pop.is_population

    gae = calc_gae(
        rewards = rewards + gamma * boot,
        values = values,
        terminated = dones,
        next_value = next_values,
        gamma = gamma,
        lam = gae_lambda,
        group_dim = -1 if misl_active else -2,
        return_advantages = True,
    )

    n_per_agent = actions.shape[0] * actions.shape[1] // pop_size
    mb_size = min(minibatch_size, n_per_agent)

    def flat(t: Tensor | None) -> Tensor | None:
        if not exists(t):
            return None
        return t.reshape(pop_size, n_per_agent, *t.shape[2:]) if is_pop else t.reshape(n_per_agent, *t.shape[2:])

    f_obs, f_wm, f_act, f_lp, f_val, f_ret, f_adv = map(
        flat, (obs, wm_embed, actions, old_log_probs, values, gae.returns, gae.advantages)
    )

    if misl_active:
        ext_adv, int_adv = f_adv[..., 0], f_adv[..., 1]
        has_ext = ext_adv.std(dim = -1, keepdim = True) > 1e-4
        w_m = where(has_ext, rearrange(member_misl_w, 'm -> m 1'), ones(pop_size, 1, device = device))
        norm_ext = where(has_ext, z_score(ext_adv), torch.zeros_like(ext_adv))
        f_adv = z_score((1.0 - w_m) * norm_ext + w_m * z_score(int_adv), dim = -1)
    else:
        f_adv = z_score(f_adv, dim = -1)

    for _ in range(k_epochs):
        perm = torch.randperm(n_per_agent)
        for s0 in range(0, n_per_agent, mb_size):
            ic = perm[s0 : s0 + mb_size]
            if ic.numel() < 2:
                continue
            ig = ic.to(device)
            sl = (slice(None), ig) if is_pop else ig
            slc = (slice(None), ic) if is_pop else ic

            mb_obs = (pix_to_float(f_obs[slc], device) if spec.pixel_obs else f_obs[sl]) if exists(f_obs) else None
            mb_wm = f_wm[sl] if exists(f_wm) else None
            mb_sk = repeat(pop_skills, 'm d -> m n d', n = ig.numel()) if misl_active else None

            ao, vals = forward_pop(pop, mb_obs, mb_wm, mb_sk, num_agents = pop_size)
            dist = action_dist(ao, spec.is_discrete)
            new_lp = reduce_action_dim(dist.log_prob(f_act[sl]), spec.is_discrete)
            ent = reduce_action_dim(dist.entropy(), spec.is_discrete)

            pi_loss = ppo_actor_loss(
                new_lp, f_lp[sl], f_adv[sl], eps_clip = eps_clip, normalize_advantages = False,
            ).mean(dim = -1)
            v_err = clipped_value_loss_fn(vals, f_val[sl], f_ret[sl], clip = value_clip, reduction = 'none')
            v_loss = value_coef * (v_err.sum(dim = -1) if misl_active else v_err).mean(dim = -1)
            loss = (pi_loss + v_loss - entropy_coef * ent.mean(dim = -1)).sum()

            opt.zero_grad()
            loss.backward()
            if exists(max_grad_norm):
                pop.clip_grad_norm_(max_grad_norm, names = 'actor')
                pop.clip_grad_norm_(max_grad_norm, names = 'critic')
                if need_obs and spec.pixel_obs:
                    pop.clip_grad_norm_(max_grad_norm, names = 'obs_vision')
            opt.step()

@torch.no_grad()
def evaluate_population(
    pop: Population,
    spec: EnvSpec,
    seeds: list[int],
    *,
    wm: GrowingJEPAWorldModel,
    use_wm: bool,
    policy_input: str,
    device: torch.device,
    skills: Tensor | None = None,
    misl: PopulationMISL | None = None,
) -> tuple[Tensor, Tensor | None]:
    pop.eval()
    num_agents = pop.pop_size if pop.is_population else 1
    num_eps = len(seeds)
    total = num_agents * num_eps
    need_obs = policy_input in ('obs_only', 'concat')

    pool = EnvPool(spec, total)
    states, pix = pool.reset(seeds = seeds * num_agents)

    start_misl = None
    if exists(misl) and exists(skills):
        start_misl = torch.from_numpy(pix.copy()) if spec.pixel_obs else torch.from_numpy(states.copy())

    eval_skills = skills.repeat_interleave(num_eps, dim = 0) if exists(skills) else None
    active = np.ones(total, dtype = bool)
    returns = np.zeros(total, dtype = np.float32)

    while active.any():
        pol_obs, wm_emb, _ = encode_inputs(states, pix, wm, need_obs = need_obs, use_wm = use_wm, device = device)
        out, _ = forward_pop(
            pop, pol_obs, wm_emb, eval_skills,
            num_agents = num_agents, envs_per_agent = num_eps if pop.is_population else None,
        )
        acts = greedy_action(out, spec.is_discrete).cpu().numpy()

        step_out = pool.step(acts, active = active, auto_reset = False)
        idx = np.flatnonzero(active)
        states[idx] = step_out['next_state'][idx]
        if spec.pixel_obs:
            pix[idx] = step_out['next_pix'][idx]
        returns[idx] += step_out['reward'][idx]
        active[idx] &= ~(step_out['terminated'][idx] | step_out['truncated'][idx])

    pool.close()

    mean_return = torch.from_numpy(returns.reshape(num_agents, num_eps).mean(axis = 1)).to(device)
    misl_return = None
    if exists(start_misl):
        end_misl = torch.from_numpy(pix) if spec.pixel_obs else torch.from_numpy(states)
        misl_return = misl.reward(start_misl, end_misl, eval_skills).reshape(num_agents, num_eps).mean(dim = 1)

    return mean_return, misl_return

# main

def main(
    env_id: str = 'Acrobot-v1',
    pixel_obs: bool = True,
    image_size: int = 64,
    frame_stack: int = 3,
    action_repeat: int | None = None,
    # population & PopuLoRA dream-screened brood GA
    pop_size: int = 8,
    total_rounds: int = 24,
    steps_per_agent: int = 512,
    envs_per_agent: int = 4,
    use_ga: bool = True,
    evolve_every: int = 4,
    ga_brood_size: int = 16,
    ga_dream_horizon: int = 12,
    ga_mutation_eps: float = 0.05,
    ga_init_eps: float = 0.08,
    # growing JEPA world model
    use_wm: bool = True,
    policy_input: str | None = None,
    wm_latent_dim: int = 32,
    wm_hidden_dim: int = 128,
    wm_horizon: int = 5,
    wm_lookahead: int = 3,
    wm_max_blocks: int = 4,
    wm_grow_every: int = 8,
    wm_warmup_steps: int = 768,
    wm_warmup_updates: int = 200,
    wm_updates_per_round: int = 48,
    wm_batch_size: int = 64,
    wm_lr: float = 1.5e-3,
    # MISL diversity (SEA-pytorch)
    use_misl: bool = True,
    misl_weight: float = 0.25,
    misl_skill_dim: int = 8,
    misl_updates_per_round: int = 16,
    # x-ppo
    hidden_dim: int = 64,
    ppo_lr: float = 5e-4,
    ppo_gamma: float = 0.99,
    ppo_gae_lambda: float = 0.95,
    ppo_eps_clip: float = 0.2,
    ppo_value_clip: float = 0.2,
    ppo_k_epochs: int = 4,
    ppo_minibatch_size: int = 64,
    ppo_value_coef: float = 0.5,
    ppo_entropy_coef: float = 0.01,
    ppo_max_grad_norm: float = 0.5,
    # eval & io
    eval_every: int = 4,
    eval_episodes: int = 6,
    final_eval_episodes: int = 12,
    seed: int = 42,
    device: str | None = None,
    save_path: str | None = None,
):
    seed_everything(seed)
    dev = resolve_device(device, pixel_obs = pixel_obs)
    if dev.type == 'cpu':
        torch.set_num_threads(1)

    spec = make_env_spec(env_id, pixel_obs, image_size, frame_stack, default(action_repeat, 2 if pixel_obs else 1))
    policy_input = 'obs_only' if not use_wm else default(policy_input, 'wm_only' if pixel_obs else 'concat')
    need_obs = policy_input in ('obs_only', 'concat')
    misl_active = bool(use_misl and pop_size >= 2)
    elite_count = min(1 if pop_size <= 2 else max(2, pop_size // 3), max(1, pop_size - 1)) if pop_size >= 2 else 1
    enc_lr_scale = 0.35

    # world model, cultivated archive, MISL, and policy population

    wm = GrowingJEPAWorldModel(
        spec,
        dim_latent = wm_latent_dim,
        hidden_dim = wm_hidden_dim,
        max_blocks = wm_max_blocks,
        lookahead_steps = wm_lookahead,
    ).to(dev)
    wm_opt = AdamW(wm.param_groups(wm_lr, enc_lr_scale = enc_lr_scale))
    archive = CultivatedArchive(spec)

    misl = None
    if misl_active:
        comp = (lambda p: wm.encode(p, use_ema = True)) if (pixel_obs and use_wm) else (None if pixel_obs else wm.obs_norm)
        comp_dim = wm_latent_dim if (pixel_obs and use_wm) else (None if pixel_obs else spec.obs_dim)
        misl = PopulationMISL(
            spec,
            state_compressor = comp,
            compressor_dim = comp_dim,
            skill_dim = misl_skill_dim,
            total_steps = max(1, total_rounds),
            discount = ppo_gamma,
        ).to(dev)

    template = WorldModelActorCritic(
        spec,
        wm_embed_dim = wm.policy_embed_dim if use_wm else 0,
        policy_input = policy_input,
        hidden_dim = hidden_dim,
        skill_dim = misl_skill_dim if misl_active else 0,
        num_critics = 2 if misl_active else 1,
    ).to(dev)

    if pop_size == 1:
        pop = Population(template)
    else:
        pop = Population(template, pop_size = pop_size, init = 'clone')
        mutate_full_gaussian_(pop, arange(1, pop_size, device = dev), ga_init_eps)
        if misl_active:
            pop.track_('skill', repel_skills(sample_spread_skills(pop_size, misl_skill_dim, dev), num_fixed = 1))

    opt = pop.optimizer(Adam, lr = ppo_lr, eps = 1e-5)

    member_misl_w = None
    if misl_active:
        member_misl_w = torch.full((pop_size,), misl_weight, dtype = torch.float32, device = dev)
        member_misl_w[0] = 0.0
        if pop_size > 2:
            span = torch.linspace(0.6 * misl_weight, 1.2 * misl_weight, pop_size - 1, device = dev)
            member_misl_w[1:] = span.clamp(max = 0.75)

    # warmup archive & world model

    t_start = time.perf_counter()
    total_env_steps, wm_pred_loss, misl_acc = 0, 0.0, 0.0

    if wm_warmup_steps > 0:
        w_envs = min(8, max(2, pop_size * envs_per_agent))
        wpool = EnvPool(spec, w_envs)
        wst, wpix = wpool.reset(seeds = seed + 50_000)
        wbuf = defaultdict(list)

        for _ in range(max(16, wm_warmup_steps // w_envs)):
            if spec.is_discrete:
                rand_a = np.random.randint(0, spec.action_dim, size = w_envs)
            else:
                rand_a = np.random.uniform(0.0, 1.0, (w_envs, spec.action_dim)).astype(np.float32)

            out = wpool.step(rand_a)
            wbuf['st'].append(torch.from_numpy(wst.copy()))
            wbuf['nst'].append(torch.from_numpy(out['final_state'].copy()))
            wbuf['act'].append(torch.from_numpy(rand_a.copy()))
            wbuf['rew'].append(torch.from_numpy(out['reward'].copy()))
            wbuf['term'].append(torch.from_numpy(out['terminated']))
            wbuf['done'].append(torch.from_numpy(out['terminated'] | out['truncated']))
            if pixel_obs:
                wbuf['fr'].append(torch.from_numpy(wpix[:, -3:].copy()))
                wbuf['nfr'].append(torch.from_numpy(out['final_frame'].copy()))
            wst, wpix = out['next_state'], out['next_pix']
            total_env_steps += w_envs

        wpool.close()
        w_states = stack(wbuf['st'], dim = 1)
        if not pixel_obs:
            wm.obs_norm.update(w_states)
        archive.add_rollout(
            w_states, stack(wbuf['nst'], 1), stack(wbuf['act'], 1),
            stack(wbuf['rew'], 1), stack(wbuf['term'], 1), stack(wbuf['done'], 1),
            frames = stack(wbuf['fr'], 1) if pixel_obs else None,
            next_frames = stack(wbuf['nfr'], 1) if pixel_obs else None,
        )
        if use_wm and len(archive) > 0:
            wm_pred_loss = train_world_model(
                wm, wm_opt, archive,
                steps = wm_warmup_updates, batch_size = wm_batch_size, horizon = wm_horizon,
                device = dev, ema_tau = 0.03,
            )
            wm.update_ema(tau = 1.0)
            wm.update_anchors(archive.sample_mastered_obs(128), num = 128, reset = True)

    # training pool & eval helper

    total_envs = pop_size * envs_per_agent
    rollout_len = max(16, steps_per_agent // envs_per_agent)
    pool = EnvPool(spec, total_envs)
    cur_st, cur_pix = pool.reset(seeds = seed)

    eval_seeds = [seed * 1000 + 100 + i for i in range(eval_episodes)]
    best_ever, best_state_dict = -float('inf'), None

    def run_eval(seeds: list[int]):
        return evaluate_population(
            pop, spec, seeds,
            wm = wm, use_wm = use_wm, policy_input = policy_input, device = dev,
            skills = pop.tracked('skill') if misl_active else None, misl = misl,
        )

    def log_round(rnd: int, fitness: Tensor):
        nonlocal best_ever, best_state_dict
        best_idx = int(fitness.argmax().item())
        best_ret, mean_ret = float(fitness[best_idx].item()), float(fitness.mean().item())
        if best_ret > best_ever:
            best_ever = best_ret
            best_state_dict = deepcopy((pop[best_idx] if pop.is_population else pop.unwrap()).state_dict())

        wm_str = f' | wm={wm_pred_loss:.4f} blk={wm.num_blocks} anc={wm.num_anchors}' if use_wm else ''
        misl_str = f' | misl={100.0 * misl_acc:4.1f}%' if misl_active else ''
        elapsed = time.perf_counter() - t_start
        print(
            f'  round {rnd:3d}/{total_rounds:3d} | steps={total_env_steps:7,d} '
            f'| best={best_ret:+7.1f} (ever={best_ever:+7.1f}) mean={mean_ret:+7.1f}'
            f'{wm_str}{misl_str} | {elapsed:5.1f}s'
        )

    mode_tag = f'PIX({image_size}x{image_size}x{frame_stack}, VisionSimba)' if pixel_obs else 'STATE'
    brood_tag = ga_brood_size if use_wm else 1
    print(f'[Pop-JEPA-MISL] {mode_tag} env={env_id} | P={pop_size} | WM={policy_input} | MISL={misl_active} | brood={brood_tag} | dev={dev}')
    log_round(0, run_eval(eval_seeds)[0])

    # main loop

    for rnd in range(1, total_rounds + 1):
        pop.train()
        pop_skills = pop.tracked('skill') if misl_active else None
        env_skills = pop_skills.repeat_interleave(envs_per_agent, dim = 0) if misl_active else None

        buf = defaultdict(list)
        for _ in range(rollout_len):
            pol_obs, wm_emb, pix_u8 = encode_inputs(cur_st, cur_pix, wm, need_obs = need_obs, use_wm = use_wm, device = dev)
            with torch.no_grad():
                ao, vals = forward_pop(
                    pop, pol_obs, wm_emb, env_skills, num_agents = pop_size, envs_per_agent = envs_per_agent,
                )
                dist = action_dist(ao, spec.is_discrete)
                acts = dist.sample()
                lps = reduce_action_dim(dist.log_prob(acts), spec.is_discrete)

            so = pool.step(acts.cpu().numpy())
            trunc = so['truncated']
            t_boot = torch.zeros_like(vals)
            if trunc.any():
                with torch.no_grad():
                    fp, fw, _ = encode_inputs(
                        so['final_state'], so['final_pix'], wm, need_obs = need_obs, use_wm = use_wm, device = dev,
                    )
                    _, fvals = forward_pop(
                        pop, fp, fw, env_skills, num_agents = pop_size, envs_per_agent = envs_per_agent,
                    )
                tm = torch.from_numpy(trunc).to(dev)
                t_boot = where(rearrange(tm, 'b -> b 1') if misl_active else tm, fvals, t_boot)

            buf['st'].append(torch.from_numpy(cur_st.copy()))
            buf['nst'].append(torch.from_numpy(so['final_state'].copy()))
            if need_obs:
                buf['obs'].append(pix_u8 if pixel_obs else pol_obs.detach())
            if use_wm:
                buf['wm'].append(wm_emb.detach())
            if pixel_obs:
                buf['fr'].append(torch.from_numpy(cur_pix[:, -3:].copy()))
                buf['nfr'].append(torch.from_numpy(so['final_frame'].copy()))
                if misl_active:
                    buf['pm'].append(pix_u8)
                    buf['npm'].append(torch.from_numpy(so['final_pix'].copy()))
            buf['act'].append(acts)
            buf['lp'].append(lps)
            buf['val'].append(vals)
            buf['rew'].append(torch.from_numpy(so['reward']).to(dev))
            buf['term'].append(torch.from_numpy(so['terminated']).to(dev))
            buf['trunc'].append(torch.from_numpy(trunc).to(dev))
            buf['boot'].append(t_boot)

            cur_st, cur_pix = so['next_state'], so['next_pix']
            total_env_steps += total_envs

        with torch.no_grad():
            lo, lw, _ = encode_inputs(cur_st, cur_pix, wm, need_obs = need_obs, use_wm = use_wm, device = dev)
            _, next_vals = forward_pop(pop, lo, lw, env_skills, num_agents = pop_size, envs_per_agent = envs_per_agent)

        b_st, b_nst = stack(buf['st'], 1), stack(buf['nst'], 1)
        b_fr, b_nfr = (stack(buf['fr'], 1), stack(buf['nfr'], 1)) if pixel_obs else (None, None)
        b_act, b_lp, b_val, b_rew = stack(buf['act'], 1), stack(buf['lp'], 1), stack(buf['val'], 1), stack(buf['rew'], 1)
        b_term, b_done, b_boot = stack(buf['term'], 1), stack(buf['term'], 1) | stack(buf['trunc'], 1), stack(buf['boot'], 1)

        archive.add_rollout(b_st, b_nst, b_act, b_rew, b_term, b_done, frames = b_fr, next_frames = b_nfr)

        if misl_active:
            misl.classifier.set_step_(rnd)
            misl.add_rollout(b_fr if pixel_obs else b_st, b_nfr if pixel_obs else b_nst, b_done, env_skills)
            misl_acc = misl.update(pop_skills, num_steps = misl_updates_per_round)
            misl_obs = (stack(buf['pm'], 1), stack(buf['npm'], 1)) if pixel_obs else (b_st.to(dev), b_nst.to(dev))
            rewards_gae = stack((b_rew, misl.reward(*misl_obs, env_skills)), dim = -1)
        else:
            rewards_gae = b_rew

        ppo_update(
            pop, opt,
            obs = stack(buf['obs'], 1) if need_obs else None,
            wm_embed = stack(buf['wm'], 1) if use_wm else None,
            actions = b_act, old_log_probs = b_lp, values = b_val, rewards = rewards_gae,
            dones = b_done, boot = b_boot, next_values = next_vals,
            spec = spec, need_obs = need_obs, pop_size = pop_size,
            pop_skills = pop_skills, member_misl_w = member_misl_w,
            gamma = ppo_gamma, gae_lambda = ppo_gae_lambda, eps_clip = ppo_eps_clip, value_clip = ppo_value_clip,
            k_epochs = ppo_k_epochs, minibatch_size = ppo_minibatch_size, value_coef = ppo_value_coef,
            entropy_coef = ppo_entropy_coef, max_grad_norm = ppo_max_grad_norm, device = dev,
        )

        # grow & train JEPA world model

        if not pixel_obs and rnd <= 4:
            wm.obs_norm.update(b_st)

        if use_wm and len(archive) > 0:
            if divisible_by(rnd, wm_grow_every):
                grew = wm.grow_capacity(wm_opt)
                added = wm.update_anchors(archive.sample_mastered_obs(256), num = 64, max_anchors = 512)
                if grew or added > 0:
                    print(f'  [wm grow] round {rnd}: blocks={wm.num_blocks}, anchors={wm.num_anchors} (+{added})')

            cosine = 0.5 * (1.0 + math.cos(math.pi * rnd / max(1, total_rounds)))
            enc_lr = wm_lr * enc_lr_scale * (0.25 + 0.75 * cosine)
            for group in wm_opt.param_groups:
                if group.get('role') == 'encoder':
                    group['lr'] = enc_lr

            wm_pred_loss = train_world_model(
                wm, wm_opt, archive,
                steps = wm_updates_per_round, batch_size = wm_batch_size, horizon = wm_horizon, device = dev,
            )

            if rnd == 2 and wm.num_blocks == 1:
                wm.update_anchors(archive.sample_mastered_obs(256), num = 128, reset = True)
            if not pixel_obs and policy_input == 'concat' and ga_brood_size > 1:
                if rnd == 2 or divisible_by(rnd, evolve_every):
                    wm.fit_obs_decoder(archive.sample_obs(min(1024, max(128, len(archive) * 4))))

        # evaluate & PopuLoRA dream-screened brood GA

        need_eval = divisible_by(rnd, eval_every) or rnd == total_rounds
        need_evolve = use_ga and pop_size >= 2 and divisible_by(rnd, evolve_every) and rnd < total_rounds

        if need_eval or need_evolve:
            fitness, misl_ret = run_eval(eval_seeds)
            if need_eval:
                log_round(rnd, fitness)
            if need_evolve:
                if exists(misl_ret) and (fitness.max() - fitness.min()) < 1e-4 and misl_ret.std() > 1e-8:
                    fitness = fitness + 1e-2 * z_score(misl_ret)
                evolve_population_(
                    pop, opt, fitness,
                    elite_count = elite_count, mutation_eps = ga_mutation_eps,
                    brood_size = ga_brood_size if use_wm else 1, dream_horizon = ga_dream_horizon, gamma = ppo_gamma,
                    wm = wm if use_wm else None, archive = archive, policy_input = policy_input,
                )

    pool.close()

    # final held-out evaluation

    final_fit, _ = run_eval([900_000 + i for i in range(final_eval_episodes)])
    final_best, final_mean = float(final_fit.max().item()), float(final_fit.mean().item())
    elapsed = time.perf_counter() - t_start
    print(f'[done] {env_id} | heldout best={final_best:+.1f} mean={final_mean:+.1f} | best_ever={best_ever:+.1f} | steps={total_env_steps:,} ({elapsed:.1f}s)')

    if exists(save_path) and exists(best_state_dict):
        Path(save_path).parent.mkdir(parents = True, exist_ok = True)
        torch.save(dict(policy = best_state_dict, wm = wm.state_dict()), save_path)

    return dict(
        heldout_best = final_best,
        heldout_mean = final_mean,
        best_ever = best_ever,
        total_env_steps = total_env_steps,
    )

if __name__ == '__main__':
    fire.Fire(main)
