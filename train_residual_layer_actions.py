# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "assoc-scan>=0.0.6",
#   "einops>=0.8.0",
#   "einx>=0.4.0",
#   "fire",
#   "gymnasium[box2d]>=1.0.0",
#   "imageio[ffmpeg]",
#   "matplotlib",
#   "mean-conc-beta>=0.2.7",
#   "numpy",
#   "torch>=2.5",
#   "torch-einops-utils>=0.2.10",
# ]
# ///

"""
Residual-Stream Layer-Action HPO (SimBa + MeanConcBeta + x-ppo).

Equips SimBa residual blocks with D-dimensional continuous `MeanConcBeta`
distributions summed into the residual stream and optimizes them jointly with
the output action head via `x_ppo.hpo_actor_loss`.

Default policy: `subset_late` ({L-2, L-1, out}), which solves 5/5 LunarLander-v3
seeds (both det & stoch) and ranks #1 across BipedalWalker-v3 metrics while
running ~2x faster than `all_layers`. For deeper networks (depth=12), strided
anchors (`fixed:0+6+11+out`) prevent deep backprop degradation.

Every policy runs through one unified exact Stochastic Computation Graph (SCG)
engine parameterized by `(sample_mask, opt_mask)` over residual blocks `0..L-1`
and the output head `L` (`out`).

Policies (presets + dynamic CLI specs `rand:<k>`, `fixed:0+5+out`, `internal:all`):
  subset_late (default)            Fixed late layers + output: {L-2, L-1, out}
  output_only / output_only_c2     Standard SimBa + MeanConcBeta output head (init_c=10/2)
  beta_res_output_only             Arch control: BetaSimBaBlock (.mean), output HPO only
  noisy_res_output_only            Noise control: all-layer ST noise, output HPO only
  rand_k1 / rand_k2 / rand_k4      Uniform random subset of size k from {0..L-1, out}
  all_stoch_rand1                  All layers sample in rollout; 1 random layer HPO
  all_layers                       All L+1 layers jointly (zero inter-layer backprop)
  all_layers_strict_local          100% backprop-free across every layer (h.detach())
  all_layers_st                    Hybrid: local HPO at every layer + ST inter-layer backprop
  subset_early / subset_l5_out     Other fixed subsets ({0,1,out}, {L-1,out}, subset_even)
  internal_rand1 / internal_all    Frozen orthogonal readout (zero output-dist optimization)

Suites (`--suite <name>`): compare | core | controls | subsets | credit | all | depth | d12

Examples:
  uv run train_residual_layer_actions.py
  uv run train_residual_layer_actions.py --suite compare --seeds 0,1,2,3,4 --workers 8
  uv run train_residual_layer_actions.py --suite all --seeds 0,1,2,3,4 --workers 8 --out experiments/main
  uv run train_residual_layer_actions.py --suite depth --seeds 0,1,2 --workers 8 --out experiments/depth
  uv run train_residual_layer_actions.py --env_name BipedalWalker-v3 --solve_return 300 --suite compare --steps 400000 --seeds 0,1,2 --record_video True
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
if (_REPO_ROOT / 'x_ppo').is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import fire
import gymnasium as gym
from gymnasium.vector import AutoresetMode, SyncVectorEnv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mean_conc_beta import Beta as MeanConcBeta
from x_ppo import calc_gae, hpo_actor_loss

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
torch.set_num_threads(1)

PRESETS = (
    'output_only', 'output_only_c2', 'beta_res_output_only', 'noisy_res_output_only',
    'rand_k1', 'all_stoch_rand1', 'rand_k2', 'rand_k4',
    'all_layers', 'all_layers_strict_local', 'all_layers_st',
    'subset_l5_out', 'subset_late', 'subset_early', 'subset_even',
    'internal_rand1', 'internal_all',
)

SUITES: dict[str, tuple[str, ...]] = dict(
    compare = ('output_only', 'subset_late'),
    core = ('output_only', 'beta_res_output_only', 'rand_k1', 'rand_k2', 'rand_k4', 'all_layers'),
    controls = ('output_only', 'output_only_c2', 'beta_res_output_only', 'noisy_res_output_only', 'all_stoch_rand1'),
    subsets = ('output_only', 'subset_early', 'subset_late', 'fixed:0+5+out', 'all_layers', 'internal_all'),
    credit = ('output_only', 'all_layers', 'all_layers_strict_local', 'all_layers_st'),
    all = (
        'output_only', 'output_only_c2', 'beta_res_output_only', 'noisy_res_output_only',
        'rand_k1', 'all_stoch_rand1', 'rand_k2', 'rand_k4',
        'all_layers', 'all_layers_strict_local', 'all_layers_st',
        'subset_early', 'subset_late', 'fixed:0+5+out', 'internal_all',
    ),
    depth = ('output_only', 'subset_late', 'all_layers'),
    d12 = ('output_only', 'subset_late', 'fixed:0+6+11+out', 'rand:3', 'all_layers'),
)


def parse_csv(val, cast = str):
    if isinstance(val, (tuple, list)):
        return tuple(cast(v) for v in val)
    if isinstance(val, str):
        return tuple(cast(v.strip()) for v in val.split(',') if v.strip())
    return (cast(val),)


def safe_name(s: str) -> str:
    return re.sub(r'[^a-zA-Z0-9_.-]+', '_', s)


def make_env(env_name: str, render_mode: str | None = None):
    if env_name.startswith('LunarLander'):
        return gym.make(env_name, continuous = True, render_mode = render_mode)
    return gym.make(env_name, render_mode = render_mode)


# --- Policy specifications & layer masks ---

def parse_policy_spec(policy_type: str, depth: int) -> dict:
    s = dict(use_beta_blocks = True, fixed_readout = False, straight_through = False, strict_local = False, out_conc_override = None, mask_mode = 'fixed', mask_arg = (depth,))
    if policy_type == 'output_only':
        s['use_beta_blocks'] = False
    elif policy_type == 'output_only_c2':
        s['use_beta_blocks'], s['out_conc_override'] = False, 2.0
    elif policy_type == 'beta_res_output_only':
        pass
    elif policy_type == 'noisy_res_output_only':
        s['straight_through'], s['mask_mode'] = True, 'all_sample_fixed_opt'
    elif policy_type in ('rand_k1', 'rand_k2', 'rand_k4') or policy_type.startswith('rand:'):
        k = int(policy_type.split(':')[1] if ':' in policy_type else policy_type.split('k')[1])
        assert 1 <= k <= depth + 1, f'rand k={k} out of range [1, {depth + 1}]'
        s['mask_mode'], s['mask_arg'] = 'rand_k', k
    elif policy_type == 'all_layers':
        s['mask_mode'] = 'all'
    elif policy_type == 'all_layers_strict_local':
        s['mask_mode'], s['strict_local'] = 'all', True
    elif policy_type == 'all_layers_st':
        s['mask_mode'], s['straight_through'] = 'all', True
    elif policy_type == 'all_stoch_rand1':
        s['mask_mode'] = 'all_stoch_rand1'
    elif policy_type == 'subset_l5_out':
        s['mask_arg'] = (depth - 1, depth)
    elif policy_type == 'subset_late':
        s['mask_arg'] = tuple(sorted({max(0, depth - 2), depth - 1, depth}))
    elif policy_type == 'subset_early':
        s['mask_arg'] = tuple(sorted({0, min(1, depth - 1), depth}))
    elif policy_type == 'subset_even':
        s['mask_arg'] = tuple(list(range(0, depth, 2)) + [depth])
    elif policy_type == 'internal_rand1':
        s['fixed_readout'], s['mask_mode'] = True, 'internal_rand1'
    elif policy_type == 'internal_all':
        s['fixed_readout'], s['mask_arg'] = True, tuple(range(depth))
    elif policy_type.startswith(('fixed:', 'internal:')):
        is_int = policy_type.startswith('internal:')
        s['fixed_readout'] = is_int
        arg = policy_type.split(':', 1)[1].strip().lower()
        if is_int and arg == 'all':
            idxs = list(range(depth))
        else:
            toks = [t.strip() for t in re.split(r'[+,]', arg) if t.strip()]
            idxs = [depth if (not is_int and t == 'out') else int(t) for t in toks]
        hi = depth - 1 if is_int else depth
        assert idxs and all(0 <= i <= hi for i in idxs), f'invalid indices in {policy_type}'
        s['mask_arg'] = tuple(sorted(set(idxs)))
    else:
        raise ValueError(f'unknown policy {policy_type!r}; use {PRESETS} or rand:<k>, fixed:<i+j+out>, internal:<i+j|all>')
    return s


def sample_layer_masks(spec: dict, bsz: int, depth: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Return (sample_mask, opt_mask) of shape (bsz, depth + 1), with opt_mask <= sample_mask."""
    n, mode = depth + 1, spec['mask_mode']
    if mode == 'all':
        m = torch.ones(bsz, n, dtype = torch.bool, device = device)
        return m, m
    if mode == 'fixed':
        m = torch.zeros(bsz, n, dtype = torch.bool, device = device)
        m[:, list(spec['mask_arg'])] = True
        return m, m
    if mode == 'all_sample_fixed_opt':
        sm = torch.ones(bsz, n, dtype = torch.bool, device = device)
        om = torch.zeros(bsz, n, dtype = torch.bool, device = device)
        om[:, list(spec['mask_arg'])] = True
        return sm, om
    if mode == 'rand_k':
        idx = torch.rand(bsz, n, device = device).topk(int(spec['mask_arg']), dim = -1).indices
        m = torch.zeros(bsz, n, dtype = torch.bool, device = device).scatter_(1, idx, True)
        return m, m
    if mode == 'all_stoch_rand1':
        sm = torch.ones(bsz, n, dtype = torch.bool, device = device)
        om = torch.zeros(bsz, n, dtype = torch.bool, device = device).scatter_(1, torch.randint(0, n, (bsz, 1), device = device), True)
        return sm, om
    if mode == 'internal_rand1':
        m = torch.zeros(bsz, n, dtype = torch.bool, device = device).scatter_(1, torch.randint(0, depth, (bsz, 1), device = device), True)
        return m, m
    raise AssertionError(mode)


# --- SimBa modules, Actor, Critic ---

class RSMNorm(nn.Module):
    """Exact Chan/Welford running observation normalizer (SimBa)."""

    def __init__(self, dim: int, eps: float = 1e-5, clip: float = 10.):
        super().__init__()
        self.dim, self.eps, self.clip = dim, eps, clip
        self.register_buffer('count', torch.tensor(1e-4, dtype = torch.float64))
        self.register_buffer('mean', torch.zeros(dim, dtype = torch.float64))
        self.register_buffer('m2', torch.ones(dim, dtype = torch.float64) * 1e-4)

    @torch.no_grad()
    def update(self, x: Tensor):
        x = x.reshape(-1, self.dim).double()
        n = x.shape[0]
        if n == 0:
            return
        b_mean = x.mean(0)
        b_m2 = ((x - b_mean) ** 2).sum(0)
        delta = b_mean - self.mean
        tot = self.count + n
        self.mean.add_(delta * (n / tot))
        self.m2.add_(b_m2 + delta.pow(2) * (self.count * n / tot))
        self.count.copy_(tot)

    def forward(self, x: Tensor) -> Tensor:
        var = (self.m2 / self.count).clamp(min = self.eps)
        return ((x - self.mean.to(x)) / var.sqrt().to(x)).clamp(-self.clip, self.clip)


class SimBaBlock(nn.Module):
    def __init__(self, dim: int, expansion: int = 2, depth: int = 6):
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.fc1 = nn.Linear(dim, dim * expansion)
        self.fc2 = nn.Linear(dim * expansion, dim)
        nn.init.orthogonal_(self.fc1.weight, gain = math.sqrt(2.))
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain = 1. / math.sqrt(2. * depth))
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.relu(self.fc1(self.norm(x))))


class BetaSimBaBlock(nn.Module):
    """SimBa residual block emitting a D-dimensional MeanConcBeta distribution."""

    def __init__(self, dim: int, expansion: int = 2, depth: int = 6, bounds = (-1., 1.), init_conc: float = 10., eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.norm = nn.RMSNorm(dim)
        self.fc1 = nn.Linear(dim, dim * expansion)
        self.fc2 = nn.Linear(dim * expansion, dim * 2)
        self.beta = MeanConcBeta(bounds = bounds, init_conc = init_conc, unimodal = True, eps = eps)
        nn.init.orthogonal_(self.fc1.weight, gain = math.sqrt(2.))
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain = 1. / math.sqrt(2. * depth))
        nn.init.zeros_(self.fc2.bias)

    def forward_params(self, x: Tensor) -> Tensor:
        return self.fc2(F.relu(self.fc1(self.norm(x)))).view(*x.shape[:-1], self.dim, 2)

    def forward(self, x: Tensor):
        return self.beta(self.forward_params(x))


class SimBaCritic(nn.Module):
    def __init__(self, obs_dim: int, dim: int = 128, depth: int = 2, expansion: int = 2):
        super().__init__()
        self.proj_in = nn.Linear(obs_dim, dim)
        nn.init.orthogonal_(self.proj_in.weight, gain = math.sqrt(2.))
        nn.init.zeros_(self.proj_in.bias)
        self.blocks = nn.ModuleList([SimBaBlock(dim, expansion, depth) for _ in range(depth)])
        self.final_norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, 1)
        nn.init.orthogonal_(self.head.weight, gain = 1.)
        nn.init.zeros_(self.head.bias)

    def forward(self, norm_obs: Tensor) -> Tensor:
        h = self.proj_in(norm_obs)
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(self.final_norm(h)).squeeze(-1)


class SimBaActor(nn.Module):
    def __init__(
        self, obs_dim: int, action_dim: int, action_bounds: np.ndarray,
        policy_type: str = 'subset_late', dim: int = 32, depth: int = 6, expansion: int = 2,
        res_bound: float = 1., layer_init_conc: float = 10., out_init_conc: float = 10.,
        action_head_gain: float = 0.5, beta_eps: float = 1e-5,
    ):
        super().__init__()
        self.policy_type = policy_type
        self.spec = parse_policy_spec(policy_type, depth)
        self.obs_dim, self.action_dim, self.dim, self.depth = obs_dim, action_dim, dim, depth
        self.use_beta_blocks = self.spec['use_beta_blocks']
        self.fixed_readout = self.spec['fixed_readout']
        self.straight_through = self.spec['straight_through']
        self.strict_local = self.spec['strict_local']

        self.proj_in = nn.Linear(obs_dim, dim)
        nn.init.orthogonal_(self.proj_in.weight, gain = 1.)
        nn.init.zeros_(self.proj_in.bias)
        self.blocks = nn.ModuleList([
            BetaSimBaBlock(dim, expansion, depth, (-res_bound, res_bound), layer_init_conc, beta_eps)
            if self.use_beta_blocks else SimBaBlock(dim, expansion, depth)
            for _ in range(depth)
        ])
        self.final_norm = nn.RMSNorm(dim)

        if self.fixed_readout:
            self.action_head = nn.Linear(dim, action_dim, bias = False)
            nn.init.orthogonal_(self.action_head.weight, gain = max(action_head_gain, 0.5))
            self.action_head.requires_grad_(False)
            self.out_beta = None
            low, high = action_bounds[:, 0], action_bounds[:, 1]
            self.register_buffer('action_mid', torch.as_tensor(0.5 * (low + high), dtype = torch.float32))
            self.register_buffer('action_half', torch.as_tensor(0.5 * (high - low), dtype = torch.float32))
        else:
            self.action_head = nn.Linear(dim, action_dim * 2)
            with torch.no_grad():
                w = self.action_head.weight.view(action_dim, 2, dim)
                nn.init.orthogonal_(w[:, 0, :], gain = action_head_gain)
                nn.init.orthogonal_(w[:, 1, :], gain = 0.01)
                nn.init.zeros_(self.action_head.bias)
            eff_conc = self.spec['out_conc_override'] or out_init_conc
            self.out_beta = MeanConcBeta(bounds = action_bounds, init_conc = eff_conc, unimodal = True, eps = beta_eps)

    def _out_params(self, h: Tensor) -> Tensor:
        return self.action_head(self.final_norm(h)).view(*h.shape[:-1], self.action_dim, 2)

    def _det_action_from_h(self, h: Tensor) -> Tensor:
        if self.fixed_readout:
            return self.action_mid + self.action_half * torch.tanh(self.action_head(self.final_norm(h)))
        return self.out_beta.mean(self._out_params(h))

    def deterministic_action(self, norm_obs: Tensor) -> Tensor:
        h = self.proj_in(norm_obs)
        for blk in self.blocks:
            h = h + (blk.beta.mean(blk.forward_params(h)) if self.use_beta_blocks else blk(h))
        return self._det_action_from_h(h)

    @torch.no_grad()
    def act_rollout(self, norm_obs: Tensor) -> dict[str, Tensor]:
        bsz, dev = norm_obs.shape[0], norm_obs.device
        s_mask, o_mask = sample_layer_masks(self.spec, bsz, self.depth, dev)
        if not self.use_beta_blocks:
            h = self.proj_in(norm_obs)
            for blk in self.blocks:
                h = h + blk(h)
            dist = self.out_beta(self._out_params(h))
            act = dist.sample()
            return dict(env_action = act, sample_mask = s_mask, opt_mask = o_mask, out_action = act, out_old_lp = dist.log_prob(act))

        layer_z = torch.zeros(bsz, self.depth, self.dim, device = dev)
        layer_old_lp = torch.zeros(bsz, self.depth, self.dim, device = dev)
        h = self.proj_in(norm_obs)

        for l, blk in enumerate(self.blocks):
            params, sm = blk.forward_params(h), s_mask[:, l]
            if sm.all():
                dist = blk.beta(params)
                z = dist.sample()
                layer_z[:, l] = z
                if o_mask[:, l].any():
                    layer_old_lp[:, l] = dist.log_prob(z)
                h = h + z
            elif not sm.any():
                h = h + blk.beta.mean(params)
            else:
                delta = blk.beta.mean(params)
                idx = sm.nonzero(as_tuple = True)[0]
                dist_sub = blk.beta(params[idx])
                z_sub = dist_sub.sample()
                delta[idx] = layer_z[idx, l] = z_sub
                if o_mask[:, l].any():
                    layer_old_lp[idx, l] = dist_sub.log_prob(z_sub)
                h = h + delta

        if self.fixed_readout:
            env_action, out_old_lp = self._det_action_from_h(h), torch.zeros(bsz, self.action_dim, device = dev)
        else:
            op, so = self._out_params(h), s_mask[:, self.depth]
            if so.all():
                od = self.out_beta(op)
                env_action = od.sample()
                out_old_lp = od.log_prob(env_action)
            elif not so.any():
                env_action, out_old_lp = self.out_beta.mean(op), torch.zeros(bsz, self.action_dim, device = dev)
            else:
                env_action, out_old_lp = self.out_beta.mean(op), torch.zeros(bsz, self.action_dim, device = dev)
                idx = so.nonzero(as_tuple = True)[0]
                od = self.out_beta(op[idx])
                a_sub = od.sample()
                env_action[idx], out_old_lp[idx] = a_sub, od.log_prob(a_sub)

        return dict(env_action = env_action, sample_mask = s_mask, opt_mask = o_mask, layer_z = layer_z, layer_old_lp = layer_old_lp, out_action = env_action, out_old_lp = out_old_lp)

    @torch.no_grad()
    def layer_diagnostics(self, norm_obs: Tensor) -> dict:
        if not self.use_beta_blocks:
            h = self.proj_in(norm_obs)
            for blk in self.blocks:
                h = h + blk(h)
            od = self.out_beta(self._out_params(h))
            b, std = od.base_dist, od.variance.sqrt().mean().item()
            return dict(layer_conc = [], layer_induced_action_std = [], out_conc = (b.concentration1 + b.concentration0).mean().item(), out_action_std = std, rollout_action_std = std)

        base_act = self.deterministic_action(norm_obs)
        concs, ind_stds = [], []
        hp = self.proj_in(norm_obs)
        for l, blk in enumerate(self.blocks):
            dist = blk(hp)
            b = dist.base_dist
            concs.append((b.concentration1 + b.concentration0).mean().item())
            diffs = []
            for _ in range(4):
                ht = hp + dist.sample()
                for j in range(l + 1, self.depth):
                    ht = ht + self.blocks[j].beta.mean(self.blocks[j].forward_params(ht))
                diffs.append((self._det_action_from_h(ht) - base_act).pow(2).mean().item())
            ind_stds.append(math.sqrt(float(np.mean(diffs))))
            hp = hp + dist.mean

        if self.fixed_readout:
            out_conc, out_std = float('nan'), 0.
        else:
            od = self.out_beta(self._out_params(hp))
            b = od.base_dist
            out_conc, out_std = (b.concentration1 + b.concentration0).mean().item(), od.variance.sqrt().mean().item()
        r_diffs = [(self.act_rollout(norm_obs)['env_action'] - base_act).pow(2).mean().item() for _ in range(4)]
        return dict(layer_conc = concs, layer_induced_action_std = ind_stds, out_conc = out_conc, out_action_std = out_std, rollout_action_std = math.sqrt(float(np.mean(r_diffs))))


# --- Unified single-pass exact SCG HPO loss ---

def _dist_hpo(dist, actions, old_lp, adv, eps_clip, target_scale, entropy_coef, per_action_dim):
    new_lp = dist.log_prob(actions)
    hpo = hpo_actor_loss(new_lp, old_lp, adv, eps_clip = eps_clip, target_scale = target_scale, per_action_dim = per_action_dim, min_advantage_std = None)
    ent = dist.entropy().mean(dim = -1) if entropy_coef > 0. else None
    with torch.no_grad():
        diff = new_lp - old_lp if per_action_dim else (new_lp.sum(-1) - old_lp.sum(-1))
        c = (diff.abs() > eps_clip).float()
        return hpo, ent, diff.abs().max().item(), (c.mean(dim = -1) if c.ndim > 1 else c).sum().item(), adv.shape[0]


def compute_policy_loss(
    actor: SimBaActor, norm_obs: Tensor, sample_mask: Tensor, opt_mask: Tensor,
    advantages: Tensor, out_action: Tensor, out_old_lp: Tensor,
    eps_clip: float, target_scale: float, entropy_coef: float, per_action_dim: bool = True,
    layer_z: Tensor | None = None, layer_old_lp: Tensor | None = None,
):
    bsz = norm_obs.shape[0]
    if not actor.use_beta_blocks:
        h = actor.proj_in(norm_obs)
        for blk in actor.blocks:
            h = h + blk(h)
        hpo, ent, mlr, csum, cnt = _dist_hpo(actor.out_beta(actor._out_params(h)), out_action, out_old_lp, advantages, eps_clip, target_scale, entropy_coef, per_action_dim)
        m_ent = ent.mean() if ent is not None else norm_obs.new_tensor(0.)
        return hpo.mean() - entropy_coef * m_ent, mlr, csum / max(cnt, 1), m_ent.item()

    per_hpo, per_ent = norm_obs.new_zeros(bsz), norm_obs.new_zeros(bsz)
    max_lr, c_sum, c_cnt = 0., 0., 0
    h = actor.proj_in(norm_obs)

    for l, blk in enumerate(actor.blocks):
        params = blk.forward_params(h.detach() if (actor.strict_local and l > 0) else h)
        om = opt_mask[:, l]
        if om.any():
            idx = None if om.all() else om.nonzero(as_tuple = True)[0]
            hpo_l, ent_l, mlr, cs, cn = _dist_hpo(
                blk.beta(params if idx is None else params[idx]),
                layer_z[:, l] if idx is None else layer_z[idx, l],
                layer_old_lp[:, l] if idx is None else layer_old_lp[idx, l],
                advantages if idx is None else advantages[idx],
                eps_clip, target_scale, entropy_coef, per_action_dim,
            )
            per_hpo = per_hpo + hpo_l if idx is None else per_hpo.index_add(0, idx, hpo_l)
            if ent_l is not None:
                per_ent = per_ent + ent_l if idx is None else per_ent.index_add(0, idx, ent_l)
            max_lr, c_sum, c_cnt = max(max_lr, mlr), c_sum + cs, c_cnt + cn

        sm = sample_mask[:, l]
        if actor.straight_through:
            m = blk.beta.mean(params)
            h = h + m + (layer_z[:, l] - m).detach()
        elif sm.all():
            h = h + layer_z[:, l]
        elif not sm.any():
            h = h + blk.beta.mean(params)
        else:
            h = h + torch.where(sm[:, None], layer_z[:, l], blk.beta.mean(params))

    oo = opt_mask[:, actor.depth]
    if not actor.fixed_readout and oo.any():
        head_in = h.detach() if actor.strict_local else h
        idx = None if oo.all() else oo.nonzero(as_tuple = True)[0]
        hpo_o, ent_o, mlr, cs, cn = _dist_hpo(
            actor.out_beta(actor._out_params(head_in if idx is None else head_in[idx])),
            out_action if idx is None else out_action[idx],
            out_old_lp if idx is None else out_old_lp[idx],
            advantages if idx is None else advantages[idx],
            eps_clip, target_scale, entropy_coef, per_action_dim,
        )
        per_hpo = per_hpo + hpo_o if idx is None else per_hpo.index_add(0, idx, hpo_o)
        if ent_o is not None:
            per_ent = per_ent + ent_o if idx is None else per_ent.index_add(0, idx, ent_o)
        max_lr, c_sum, c_cnt = max(max_lr, mlr), c_sum + cs, c_cnt + cn

    denom = opt_mask.float().sum(dim = -1).clamp(min = 1.)
    m_ent = (per_ent / denom).mean() if entropy_coef > 0. else norm_obs.new_tensor(0.)
    return (per_hpo / denom).mean() - entropy_coef * m_ent, max_lr, c_sum / max(c_cnt, 1), m_ent.item()


# --- Evaluation & MP4 video recording ---

@torch.no_grad()
def evaluate_vec(eval_envs, actor: SimBaActor, obs_norm: RSMNorm, eval_seeds: list[int], low: Tensor, high: Tensor, max_steps: int, solve_return: float, stochastic: bool = False) -> dict[str, float]:
    obs_list = [env.reset(seed = s)[0] for env, s in zip(eval_envs, eval_seeds)]
    ep_ret, active = np.zeros(len(eval_seeds), dtype = np.float64), list(range(len(eval_seeds)))
    for _ in range(max_steps):
        if not active:
            break
        norm_obs = obs_norm(torch.from_numpy(np.asarray([obs_list[i] for i in active], dtype = np.float32)))
        acts = (actor.act_rollout(norm_obs)['env_action'] if stochastic else actor.deterministic_action(norm_obs)).clamp(low, high).numpy()
        nxt = []
        for idx, act in zip(active, acts):
            obs_i, r, term, trunc, _ = eval_envs[idx].step(act)
            ep_ret[idx] += float(r)
            obs_list[idx] = obs_i
            if not (term or trunc):
                nxt.append(idx)
        active = nxt
    return dict(mean = float(np.mean(ep_ret)), std = float(np.std(ep_ret)), median = float(np.median(ep_ret)), solve_rate = float(np.mean(ep_ret >= solve_return)))


@torch.no_grad()
def record_policy_video(actor: SimBaActor, obs_norm: RSMNorm, env_name: str, video_path: Path, eval_seeds: list[int], low: Tensor, high: Tensor, max_steps: int, fps: int = 30) -> list[float]:
    import imageio.v2 as iio
    video_path.parent.mkdir(parents = True, exist_ok = True)
    env, rets = make_env(env_name, render_mode = 'rgb_array'), []
    def _pad(f):
        ph, pw = (16 - f.shape[0] % 16) % 16, (16 - f.shape[1] % 16) % 16
        return f if (ph == 0 and pw == 0) else np.pad(f, ((0, ph), (0, pw), (0, 0)))
    with iio.get_writer(str(video_path), fps = fps, codec = 'libx264', macro_block_size = 16) as writer:
        for s in eval_seeds:
            obs, _ = env.reset(seed = s)
            frame, ep_ret = env.render(), 0.
            if frame is not None:
                writer.append_data(_pad(frame))
            for _ in range(max_steps):
                act = actor.deterministic_action(obs_norm(torch.as_tensor(obs, dtype = torch.float32).unsqueeze(0)))[0].clamp(low, high).numpy()
                obs, r, term, trunc, _ = env.step(act)
                ep_ret, frame = ep_ret + float(r), env.render()
                if frame is not None:
                    writer.append_data(_pad(frame))
                if term or trunc:
                    break
            rets.append(ep_ret)
            if frame is not None:
                for _ in range(max(1, fps // 3)):
                    writer.append_data(_pad(frame))
    env.close()
    return rets


# --- Training loop ---

def train_one(
    policy_type: str = 'subset_late', seed: int = 0, env_name: str = 'LunarLander-v3',
    total_steps: int = 300_000, num_envs: int = 8, rollout_steps: int = 256,
    minibatch: int = 128, epochs: int = 6, actor_dim: int = 32, actor_depth: int = 6,
    actor_expansion: int = 2, critic_dim: int = 128, critic_depth: int = 2,
    res_bound: float = 1., layer_init_conc: float = 10., out_init_conc: float = 10.,
    action_head_gain: float = 0.5, lr: float = 3e-4, critic_lr: float = 1.5e-3,
    gamma: float = 0.99, lam: float = 0.95, eps_clip: float = 0.2, target_scale: float = 1.25,
    entropy_coef: float = 0.0, per_action_dim: bool = True, grad_clip: float = 0.5,
    critic_grad_clip: float = 1.0, eval_every: int = 10, eval_episodes: int = 20,
    solve_return: float = 200., checkpoint_path: str | None = None,
    video_path: str | None = None, video_episodes: int = 3, verbose: bool = False,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)

    envs = SyncVectorEnv([lambda: make_env(env_name) for _ in range(num_envs)], autoreset_mode = AutoresetMode.SAME_STEP)
    eval_envs = [make_env(env_name) for _ in range(eval_episodes)]
    obs_dim, act_dim = int(envs.single_observation_space.shape[0]), int(envs.single_action_space.shape[0])
    bounds = np.stack([envs.single_action_space.low, envs.single_action_space.high], axis = -1)
    low, high = torch.as_tensor(envs.single_action_space.low, dtype = torch.float32), torch.as_tensor(envs.single_action_space.high, dtype = torch.float32)
    max_ep_steps = envs.envs[0].spec.max_episode_steps or 1000

    obs_norm = RSMNorm(obs_dim)
    actor = SimBaActor(obs_dim, act_dim, bounds, policy_type, actor_dim, actor_depth, actor_expansion, res_bound, layer_init_conc, out_init_conc, action_head_gain)
    critic = SimBaCritic(obs_dim, critic_dim, critic_depth)
    actor_params = [p for p in actor.parameters() if p.requires_grad]
    critic_params = list(critic.parameters())
    opt_actor, opt_critic = torch.optim.Adam(actor_params, lr = lr), torch.optim.Adam(critic_params, lr = critic_lr)

    eval_seeds = [10_000_000 + seed * 1_000 + i for i in range(eval_episodes)]
    obs, _ = envs.reset(seed = seed)
    ep_returns = np.zeros(num_envs, dtype = np.float64)
    obs_norm.update(torch.as_tensor(obs, dtype = torch.float32))
    init_diag = actor.layer_diagnostics(torch.randn(128, obs_dim))

    rollout_total = num_envs * rollout_steps
    updates = int(math.ceil(total_steps / rollout_total))
    curve, diagnostics, t0 = [], [], time.time()

    ev0 = evaluate_vec(eval_envs, actor, obs_norm, eval_seeds, low, high, max_ep_steps, solve_return)
    ev0_s = evaluate_vec(eval_envs, actor, obs_norm, eval_seeds, low, high, max_ep_steps, solve_return, stochastic = True)
    curve.append(dict(step = 0, **ev0, stoch_mean = ev0_s['mean'], stoch_solve_rate = ev0_s['solve_rate'], wall_sec = time.time() - t0))

    for upd in range(updates):
        b_obs = torch.zeros(rollout_steps, num_envs, obs_dim)
        b_rew = torch.zeros(rollout_steps, num_envs)
        b_term = torch.zeros(rollout_steps, num_envs, dtype = torch.bool)
        b_trunc = torch.zeros(rollout_steps, num_envs, dtype = torch.bool)
        b_val, b_nval = torch.zeros(rollout_steps, num_envs), torch.zeros(rollout_steps, num_envs)
        b_sm = torch.zeros(rollout_steps, num_envs, actor_depth + 1, dtype = torch.bool)
        b_om = torch.zeros(rollout_steps, num_envs, actor_depth + 1, dtype = torch.bool)
        b_oa, b_olp = torch.zeros(rollout_steps, num_envs, act_dim), torch.zeros(rollout_steps, num_envs, act_dim)
        b_lz = torch.zeros(rollout_steps, num_envs, actor_depth, actor_dim) if actor.use_beta_blocks else None
        b_llp = torch.zeros(rollout_steps, num_envs, actor_depth, actor_dim) if actor.use_beta_blocks else None
        done_rets = []

        for t in range(rollout_steps):
            obs_t = torch.as_tensor(obs, dtype = torch.float32)
            norm_obs = obs_norm(obs_t)
            with torch.no_grad():
                val, step_out = critic(norm_obs), actor.act_rollout(norm_obs)
            next_obs, reward, term, trunc, info = envs.step(step_out['env_action'].clamp(low, high).numpy())
            true_next = next_obs.copy()
            if 'final_obs' in info and '_final_obs' in info:
                for i in range(num_envs):
                    if info['_final_obs'][i]:
                        true_next[i] = info['final_obs'][i]
            with torch.no_grad():
                nval = critic(obs_norm(torch.as_tensor(true_next, dtype = torch.float32)))

            b_obs[t], b_rew[t] = obs_t, torch.as_tensor(reward, dtype = torch.float32)
            b_term[t], b_trunc[t] = torch.as_tensor(term, dtype = torch.bool), torch.as_tensor(trunc, dtype = torch.bool)
            b_val[t], b_nval[t] = val, nval
            b_sm[t], b_om[t] = step_out['sample_mask'], step_out['opt_mask']
            b_oa[t], b_olp[t] = step_out['out_action'], step_out['out_old_lp']
            if b_lz is not None:
                b_lz[t], b_llp[t] = step_out['layer_z'], step_out['layer_old_lp']

            ep_returns += reward
            for i in range(num_envs):
                if term[i] or trunc[i]:
                    done_rets.append(float(ep_returns[i]))
                    ep_returns[i] = 0.
            obs = next_obs

        with torch.no_grad():
            gae = calc_gae(rewards = b_rew.T, values = b_val.T, next_values = b_nval.T, terminated = b_term.T, truncated = b_trunc.T, gamma = gamma, lam = lam, use_accelerated = False, return_advantages = True)
            adv, ret = gae.advantages.T.reshape(-1), gae.returns.T.reshape(-1)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        f_raw = b_obs.reshape(rollout_total, obs_dim)
        f_obs = obs_norm(f_raw)
        f_sm, f_om = b_sm.reshape(rollout_total, actor_depth + 1), b_om.reshape(rollout_total, actor_depth + 1)
        f_oa, f_olp = b_oa.reshape(rollout_total, act_dim), b_olp.reshape(rollout_total, act_dim)
        f_lz = b_lz.reshape(rollout_total, actor_depth, actor_dim) if b_lz is not None else None
        f_llp = b_llp.reshape(rollout_total, actor_depth, actor_dim) if b_llp is not None else None

        u_mlr = u_clip = u_ent = u_agn = u_cgn = u_vl = 0.
        nb = 0
        for _ in range(epochs):
            perm = torch.randperm(rollout_total)
            for s in range(0, rollout_total, minibatch):
                b = perm[s:s + minibatch]
                ploss, mlr, clp, ent = compute_policy_loss(
                    actor, f_obs[b], f_sm[b], f_om[b], adv[b], f_oa[b], f_olp[b],
                    eps_clip, target_scale, entropy_coef, per_action_dim,
                    f_lz[b] if f_lz is not None else None, f_llp[b] if f_llp is not None else None,
                )
                opt_actor.zero_grad()
                ploss.backward()
                agn = torch.nn.utils.clip_grad_norm_(actor_params, grad_clip if grad_clip > 0 else float('inf'))
                opt_actor.step()

                vloss = F.mse_loss(critic(f_obs[b]), ret[b])
                opt_critic.zero_grad()
                vloss.backward()
                cgn = torch.nn.utils.clip_grad_norm_(critic_params, critic_grad_clip if critic_grad_clip > 0 else float('inf'))
                opt_critic.step()

                u_mlr, u_clip, u_ent, u_agn, u_cgn, u_vl, nb = max(u_mlr, mlr), u_clip + clp, u_ent + ent, u_agn + float(agn), u_cgn + float(cgn), u_vl + vloss.item(), nb + 1

        obs_norm.update(f_raw)
        step = (upd + 1) * rollout_total
        diag = dict(step = step, train_return = float(np.mean(done_rets)) if done_rets else None, max_abs_log_ratio = u_mlr, clipped_fraction = u_clip / nb, entropy = u_ent / nb, actor_grad_norm = u_agn / nb, critic_grad_norm = u_cgn / nb, value_loss = u_vl / nb)

        if (upd + 1) % eval_every == 0 or (upd + 1) == updates:
            ev = evaluate_vec(eval_envs, actor, obs_norm, eval_seeds, low, high, max_ep_steps, solve_return)
            ev_s = evaluate_vec(eval_envs, actor, obs_norm, eval_seeds, low, high, max_ep_steps, solve_return, stochastic = True)
            ld = actor.layer_diagnostics(f_obs[:128])
            diag['layer_diag'] = ld
            curve.append(dict(step = step, **ev, stoch_mean = ev_s['mean'], stoch_solve_rate = ev_s['solve_rate'], wall_sec = time.time() - t0))
            if verbose:
                tr = f"{diag['train_return']:+6.1f}" if diag['train_return'] is not None else '   nan'
                print(f"[{policy_type:22s} s{seed}] step {step:6d} | train {tr} | det {ev['mean']:+6.1f} | stoch {ev_s['mean']:+6.1f} | |lr| {u_mlr:.2f} | r_std {ld['rollout_action_std']:.3f} | {time.time()-t0:.0f}s", flush = True)
        diagnostics.append(diag)

    final_stoch = evaluate_vec(eval_envs, actor, obs_norm, eval_seeds, low, high, max_ep_steps, solve_return, stochastic = True)
    if checkpoint_path is not None:
        torch.save(dict(policy_type = policy_type, actor = actor.state_dict(), critic = critic.state_dict(), obs_norm = obs_norm.state_dict()), checkpoint_path)
    video_rets = record_policy_video(actor, obs_norm, env_name, Path(video_path), eval_seeds[:video_episodes], low, high, max_ep_steps) if video_path else None
    envs.close()
    for e in eval_envs:
        e.close()

    c_det, c_st, c_steps = [c['mean'] for c in curve], [c['stoch_mean'] for c in curve], [c['step'] for c in curve]
    d_sol, s_sol = [c['step'] for c in curve if c['mean'] >= solve_return], [c['step'] for c in curve if c['stoch_mean'] >= solve_return]
    return dict(
        policy_type = policy_type, seed = seed,
        config = dict(
            env_name = env_name, total_steps = updates * rollout_total, actor_dim = actor_dim, actor_depth = actor_depth,
            res_bound = res_bound, layer_init_conc = layer_init_conc, out_init_conc = out_init_conc,
            lr = lr, critic_lr = critic_lr, epochs = epochs, minibatch = minibatch, solve_return = solve_return,
            actor_num_params = sum(p.numel() for p in actor_params), critic_num_params = sum(p.numel() for p in critic_params),
        ),
        init_diag = init_diag, curve = curve, diagnostics = diagnostics,
        auc = float(np.trapezoid(c_det, c_steps) / max(c_steps[-1], 1)),
        stoch_auc = float(np.trapezoid(c_st, c_steps) / max(c_steps[-1], 1)),
        best = float(max(c_det)), best_stoch = float(max(c_st)),
        final = float(c_det[-1]), final_3_mean = float(np.mean(c_det[-3:])), final_stoch_3_mean = float(np.mean(c_st[-3:])),
        final_solve_rate = float(curve[-1]['solve_rate']), final_stoch_eval = final_stoch,
        first_solved_step = d_sol[0] if d_sol else None, first_stoch_solved_step = s_sol[0] if s_sol else None,
        max_abs_log_ratio = float(max(d['max_abs_log_ratio'] for d in diagnostics)),
        mean_clipped_fraction = float(np.mean([d['clipped_fraction'] for d in diagnostics])),
        video_path = video_path, video_returns = video_rets, wall_sec = time.time() - t0,
    )


def _worker(kwargs: dict) -> dict:
    return train_one(**kwargs)


# --- Exact paired Student-t test (pure stdlib) & reporting / plotting ---

def _betacf(a: float, b: float, x: float) -> float:
    fpmin, qab, qap, qam = 1e-30, a + b, a + 1., a - 1.
    d0 = 1. - qab * x / qap
    c, d = 1., 1. / (d0 if abs(d0) >= fpmin else fpmin)
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1. + aa * d
            d = 1. / (d if abs(d) >= fpmin else fpmin)
            c = 1. + aa / (c if abs(c) >= fpmin else fpmin)
            c = c if abs(c) >= fpmin else fpmin
            delta = d * c
            h *= delta
            if abs(delta - 1.) < 1e-12:
                return h
    return h


def paired_ttest(deltas: list[float]) -> tuple[float | None, float | None]:
    n = len(deltas)
    if n < 2:
        return None, None
    arr = np.asarray(deltas, dtype = np.float64)
    sd = float(arr.std(ddof = 1))
    if sd == 0.:
        return (0., 1.) if arr.mean() == 0 else (math.copysign(float('inf'), arr.mean()), 0.)
    t, df = float(arr.mean() / (sd / math.sqrt(n))), n - 1
    x, a, b = df / (df + t * t), 0.5 * df, 0.5
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1. - x))
    p = bt * _betacf(a, b, x) / a if x < (a + 1.) / (a + b + 2.) else 1. - bt * _betacf(b, a, 1. - x) / b
    return t, p


def summarize(results: list[dict], out_dir: Path, baseline: str = 'output_only') -> dict:
    by_p: dict[str, list[dict]] = {}
    for r in results:
        by_p.setdefault(r['policy_type'], []).append(r)
    base = {r['seed']: r for r in by_p.get(baseline, [])}
    summary = {}
    for ptype, runs in by_p.items():
        runs = sorted(runs, key = lambda r: r['seed'])
        ddof = 1 if len(runs) > 1 else 0
        aucs, saucs = [r['auc'] for r in runs], [r.get('stoch_auc', r['auc']) for r in runs]
        fins, sfins = [r['final_3_mean'] for r in runs], [r.get('final_stoch_3_mean', r['final_stoch_eval']['mean']) for r in runs]
        p_det = [r['auc'] - base[r['seed']]['auc'] for r in runs if r['seed'] in base and ptype != baseline]
        p_st = [r.get('stoch_auc', r['auc']) - base[r['seed']].get('stoch_auc', base[r['seed']]['auc']) for r in runs if r['seed'] in base and ptype != baseline]
        t_det, pv_det = paired_ttest(p_det)
        _, pv_st = paired_ttest(p_st)
        summary[ptype] = dict(
            runs = len(runs), actor_params = runs[0]['config']['actor_num_params'], actor_depth = runs[0]['config']['actor_depth'],
            solved = sum(r['first_solved_step'] is not None for r in runs),
            stoch_solved = sum(r.get('first_stoch_solved_step') is not None for r in runs),
            auc_mean = float(np.mean(aucs)), auc_std = float(np.std(aucs, ddof = ddof)),
            stoch_auc_mean = float(np.mean(saucs)), stoch_auc_std = float(np.std(saucs, ddof = ddof)),
            final_mean = float(np.mean(fins)), final_std = float(np.std(fins, ddof = ddof)),
            final_stoch_mean = float(np.mean(sfins)), final_stoch_std = float(np.std(sfins, ddof = ddof)),
            paired_auc_delta_mean = float(np.mean(p_det)) if p_det else None,
            paired_auc_t = t_det, paired_auc_p = pv_det, paired_stoch_auc_p = pv_st,
            paired_auc_wins = f"{sum(d > 0 for d in p_det)}/{len(p_det)}" if p_det else None,
            max_abs_log_ratio = float(np.mean([r['max_abs_log_ratio'] for r in runs])),
            mean_wall_sec = float(np.mean([r['wall_sec'] for r in runs])),
        )
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent = 2))
    return summary


def plot_results(results: list[dict], out_dir: Path, solve_return: float = 200.):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    by_p: dict[str, list[dict]] = {}
    for r in results:
        by_p.setdefault(r['policy_type'], []).append(r)
    ordered = [p for p in PRESETS if p in by_p] + sorted(p for p in by_p if p not in PRESETS)
    colors = plt.cm.tab20.colors

    fig, axes = plt.subplots(1, 3, figsize = (17.0, 5.4), gridspec_kw = dict(width_ratios = [1.3, 1.3, 1.05]))
    for i, ptype in enumerate(ordered):
        runs, c = by_p[ptype], colors[i % len(colors)]
        steps = np.array([e['step'] for e in runs[0]['curve']]) / 1000.
        for ax, key in ((axes[0], 'mean'), (axes[1], 'stoch_mean')):
            mat = np.array([[e[key] for e in r['curve']] for r in runs])
            m, se = mat.mean(0), mat.std(0) / math.sqrt(len(runs))
            ax.plot(steps, m, color = c, lw = 2.0, label = ptype)
            ax.fill_between(steps, m - se, m + se, color = c, alpha = 0.12)
        aucs = [r['auc'] for r in runs]
        axes[2].barh(i, np.mean(aucs), color = c, alpha = 0.72, height = 0.65)
        axes[2].scatter(aucs, np.full(len(aucs), i), color = 'black', s = 20, zorder = 5, alpha = 0.85)

    for ax, title in ((axes[0], 'Deterministic (.mean) eval'), (axes[1], 'Stochastic (rollout) eval')):
        ax.axhline(solve_return, color = 'black', lw = 0.9, ls = ':')
        ax.set_xlabel('Environment steps (thousands)'); ax.set_ylabel('Return (mean ± SE)'); ax.set_title(title); ax.grid(alpha = 0.22)
    axes[2].set_yticks(np.arange(len(ordered))); axes[2].set_yticklabels(ordered, fontsize = 8.2); axes[2].invert_yaxis()
    axes[2].set_xlabel('Deterministic AUC'); axes[2].set_title('Sample efficiency across seeds'); axes[2].axvline(0., color = 'black', lw = 0.7, alpha = 0.5); axes[2].grid(axis = 'x', alpha = 0.22)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc = 'lower center', bbox_to_anchor = (0.42, -0.14 if len(ordered) > 8 else -0.06), ncol = min(5, max(2, (len(labels) + 1) // 2)), frameon = False, fontsize = 8.0)
    fig.tight_layout()
    fig.savefig(out_dir / 'curves.png', dpi = 180, bbox_inches = 'tight')
    plt.close(fig)


def plot_depth_scaling(depth_summaries: dict[int, dict], policies: tuple[str, ...], out_dir: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    depths = sorted(depth_summaries)
    fig, axes = plt.subplots(1, 3, figsize = (14.5, 4.2))
    for ax, (mk, sk, title) in zip(axes, (('auc_mean', 'auc_std', 'Deterministic AUC'), ('stoch_auc_mean', 'stoch_auc_std', 'Stochastic AUC'), ('final_mean', 'final_std', 'Final deterministic return'))):
        for p in policies:
            xs = [d for d in depths if p in depth_summaries[d]]
            ys = [depth_summaries[d][p][mk] for d in xs]
            es = [depth_summaries[d][p][sk] / math.sqrt(max(1, depth_summaries[d][p]['runs'])) for d in xs]
            if xs:
                ax.errorbar(xs, ys, yerr = es, marker = 'o', lw = 2.0, capsize = 4, label = p)
        ax.set_xticks(depths); ax.set_xlabel('Actor depth (SimBa layers)'); ax.set_ylabel('Return (mean ± SE)'); ax.set_title(title); ax.grid(alpha = 0.22); ax.legend(frameon = False)
    fig.tight_layout()
    fig.savefig(out_dir / 'depth_scaling.png', dpi = 180, bbox_inches = 'tight')
    plt.close(fig)


# --- Runner & CLI ---

def _save_and_log(res: dict, out_dir: Path):
    (out_dir / f"{safe_name(res['policy_type'])}_s{res['seed']}.json").write_text(json.dumps(res, indent = 2))
    sol = f"{res['first_solved_step']/1000:.0f}k" if res['first_solved_step'] is not None else 'never'
    print(f"done {res['policy_type']:24s} s{res['seed']} | AUC {res['auc']:+6.1f} | stAUC {res['stoch_auc']:+6.1f} | detFin {res['final_3_mean']:+6.1f} | stFin {res['final_stoch_3_mean']:+6.1f} | solve@{sol:>5s} | max|lr| {res['max_abs_log_ratio']:.2f} | ({res['wall_sec']:.0f}s)", flush = True)


def _run_depth(policies: tuple[str, ...], seeds: tuple[int, ...], out_dir: Path, actor_depth: int, workers: int, resume: bool, plot: bool, save_models: bool, record_video: bool, video_episodes: int, train_kwargs: dict) -> dict:
    for p in policies:
        parse_policy_spec(p, actor_depth)
    out_dir.mkdir(parents = True, exist_ok = True)

    jobs = [
        dict(
            policy_type = ptype, seed = seed, actor_depth = actor_depth,
            checkpoint_path = str(out_dir / f'{safe_name(ptype)}_s{seed}.pt') if save_models else None,
            video_path = str(out_dir / 'videos' / f'{safe_name(ptype)}_s{seed}.mp4') if record_video else None,
            video_episodes = video_episodes, **train_kwargs,
        )
        for ptype in policies for seed in seeds
        if not (resume and (out_dir / f'{safe_name(ptype)}_s{seed}.json').exists())
    ]

    t0 = time.time()
    if jobs:
        if workers <= 1 or len(jobs) == 1:
            for job in jobs:
                _save_and_log(train_one(**job), out_dir)
        else:
            with ProcessPoolExecutor(max_workers = min(workers, len(jobs))) as pool:
                for fut in as_completed([pool.submit(_worker, j) for j in jobs]):
                    _save_and_log(fut.result(), out_dir)

    results = [r for r in (json.loads(p.read_text()) for p in sorted(out_dir.glob('*_s*.json'))) if 'policy_type' in r]
    summary = summarize(results, out_dir)
    ordered = [p for p in PRESETS if p in summary] + sorted(p for p in summary if p not in PRESETS)

    print(f'\n=== Summary (depth={actor_depth}, {time.time()-t0:.1f}s wall, {len(results)} runs) ===')
    hdr = f"{'policy':24s} | {'runs':>4s} | {'dSol':>4s} | {'sSol':>4s} | {'Det AUC':>14s} | {'Stoch AUC':>14s} | {'Det Fin':>7s} | {'St Fin':>7s} | {'ΔDetAUC':>8s} | {'p_det':>6s} | {'wins':>5s}"
    print(hdr + '\n' + '-' * len(hdr))
    for p in ordered:
        s = summary[p]
        da = f"{s['paired_auc_delta_mean']:+7.1f}" if s['paired_auc_delta_mean'] is not None else ('   base' if p == 'output_only' else '      -')
        pv = f"{s['paired_auc_p']:.4f}" if s['paired_auc_p'] is not None else '     -'
        print(f"{p:24s} | {s['runs']:4d} | {s['solved']:2d}/{s['runs']:<1d} | {s['stoch_solved']:2d}/{s['runs']:<1d} | {s['auc_mean']:+6.1f} ± {s['auc_std']:4.1f} | {s['stoch_auc_mean']:+6.1f} ± {s['stoch_auc_std']:4.1f} | {s['final_mean']:+7.1f} | {s['final_stoch_mean']:+7.1f} | {da:>8s} | {pv:>6s} | {(s['paired_auc_wins'] or '  -'):>5s}")

    if plot and results:
        plot_results(results, out_dir, solve_return = train_kwargs['solve_return'])
        print(f'Saved plot to {out_dir / "curves.png"}')
    return summary


def run(
    policies = 'subset_late', suite = None, seeds = '0', depths = None, out = 'experiments/residual_layer_actions',
    env_name = 'LunarLander-v3', steps = 300_000, num_envs = 8, rollout_steps = 256,
    minibatch = 128, epochs = 6, actor_dim = 32, actor_depth = 6, actor_expansion = 2,
    critic_dim = 128, critic_depth = 2, res_bound = 1., layer_init_conc = 10., out_init_conc = 10.,
    action_head_gain = 0.5, lr = 3e-4, critic_lr = 1.5e-3, gamma = 0.99, lam = 0.95,
    eps_clip = 0.2, target_scale = 1.25, entropy_coef = 0.0, per_action_dim = True,
    grad_clip = 0.5, critic_grad_clip = 1.0, eval_every = 10, eval_episodes = 20,
    solve_return = 200., workers = 8, resume = True, plot = True,
    save_models = False, record_video = False, video_episodes = 3, verbose = False,
):
    """Train or benchmark residual-stream layer-action HPO policies (default: `subset_late`)."""
    if suite is not None:
        assert suite in SUITES, f'unknown suite {suite!r}; expected one of {tuple(SUITES)}'
        resolved_policies = SUITES[suite] if policies == 'subset_late' else parse_csv(policies, str)
        if suite == 'depth' and depths is None:
            depths = (2, 6, 12)
        if suite == 'd12' and actor_depth == 6:
            actor_depth = 12
    else:
        resolved_policies = parse_csv(policies, str)

    resolved_seeds, out_dir = parse_csv(seeds, int), Path(out)
    train_kwargs = dict(
        env_name = env_name, total_steps = steps, num_envs = num_envs, rollout_steps = rollout_steps,
        minibatch = minibatch, epochs = epochs, actor_dim = actor_dim, actor_expansion = actor_expansion,
        critic_dim = critic_dim, critic_depth = critic_depth, res_bound = res_bound,
        layer_init_conc = layer_init_conc, out_init_conc = out_init_conc, action_head_gain = action_head_gain,
        lr = lr, critic_lr = critic_lr, gamma = gamma, lam = lam, eps_clip = eps_clip,
        target_scale = target_scale, entropy_coef = entropy_coef, per_action_dim = per_action_dim,
        grad_clip = grad_clip, critic_grad_clip = critic_grad_clip, eval_every = eval_every,
        eval_episodes = eval_episodes, solve_return = solve_return, verbose = verbose,
    )
    if depths is None:
        _run_depth(resolved_policies, resolved_seeds, out_dir, int(actor_depth), workers, resume, plot, save_models, record_video, video_episodes, train_kwargs)
        return
    depth_summaries = {}
    out_dir.mkdir(parents = True, exist_ok = True)
    for d in parse_csv(depths, int):
        depth_summaries[d] = _run_depth(resolved_policies, resolved_seeds, out_dir / f'd{d}', d, workers, resume, plot, save_models, record_video, video_episodes, train_kwargs)
    (out_dir / 'depth_summary.json').write_text(json.dumps({str(k): v for k, v in depth_summaries.items()}, indent = 2))
    if plot:
        plot_depth_scaling(depth_summaries, resolved_policies, out_dir)
        print(f'Saved depth scaling plot to {out_dir / "depth_scaling.png"}')


if __name__ == '__main__':
    fire.Fire(run)
