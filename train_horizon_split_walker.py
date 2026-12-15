# /// script
# dependencies = [
#   "assoc-scan>=0.0.6",
#   "einops>=0.8.0",
#   "einx>=0.4.3",
#   "fire",
#   "gymnasium[mujoco]>=1.0.0",
#   "numpy",
#   "torch>=2.5",
#   "torch-einops-utils>=0.2.10",
# ]
# ///
"""
Horizon-Split PPO on official Gymnasium MuJoCo Walker2d-v5 using x-ppo.

Reference:
    Fan Yang, David Hoeller, Mitja Alge, Dylan Vogel, Julian Nubert,
    Nikita Rudin, Cesar Cadena, and Marco Hutter.
    "LoNG: Learning Unified Humanoid Locomotion, Navigation, and Gaze."
    arXiv:2612.15247 (2026). https://arxiv.org/abs/2612.15247

Decomposes Walker2d-v5 into a dense short-horizon stability channel (22-step fall
timescale, gamma = 0.95) and a sparse final-window forward displacement channel
(r_nav = 0 for the first 450/500 steps, gamma = 0.997), evaluated on unmodified
official Walker2d-v5 episodic return, forward distance x_T, and fall rate.

Usage:
    uv run --with mujoco python train_horizon_split_walker.py --mode horizon_split --total_steps 1200000 --seed 42
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import fire
import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, AutoresetMode
import numpy as np
import torch
from einops import rearrange
from torch import Tensor, nn
from torch.distributions import Normal
from torch.nn import ELU, Linear, Module, Sequential

from x_ppo import (
    calc_gae,
    clipped_value_loss_fn,
    grouped_actor_loss,
    hpo_actor_loss,
    ppo_actor_loss,
    spo_actor_loss,
)

# constants

OBS_DIM = 17
PRIV_OBS_DIM = 19    # official 17-dim obs + [x_pos / 10, remaining_time_frac]
ACTION_DIM = 6

ACTOR_LOSS_FNS = dict(
    ppo = ppo_actor_loss,
    spo = spo_actor_loss,
    hpo = hpo_actor_loss,
)

MODE_PRESETS = dict(
    horizon_split       = dict(critics = 2, gamma = (0.95, 0.997),  lam = (0.95, 0.97), combine = 'loss',      native = False),
    horizon_split_adv   = dict(critics = 2, gamma = (0.95, 0.997),  lam = (0.95, 0.97), combine = 'advantage', native = False),
    split_nav_common    = dict(critics = 2, gamma = (0.95, 0.99),   lam = (0.95, 0.95), combine = 'loss',      native = False),
    two_common          = dict(critics = 2, gamma = (0.99, 0.99),   lam = (0.95, 0.95), combine = 'loss',      native = False),
    two_short           = dict(critics = 2, gamma = (0.95, 0.95),   lam = (0.95, 0.95), combine = 'loss',      native = False),
    two_long            = dict(critics = 2, gamma = (0.997, 0.997), lam = (0.97, 0.97), combine = 'loss',      native = False),
    single_common       = dict(critics = 1, gamma = 0.99,           lam = 0.95,         combine = 'single',    native = False),
    single_long         = dict(critics = 1, gamma = 0.997,          lam = 0.97,         combine = 'single',    native = False),
    dense_native_single = dict(critics = 1, gamma = 0.99,           lam = 0.95,         combine = 'single',    native = True),
)

# helpers

def exists(val):
    return val is not None

def ortho_init(layer: Linear, gain: float = math.sqrt(2.)) -> Linear:
    if gain == 0.:
        nn.init.zeros_(layer.weight)
    else:
        nn.init.orthogonal_(layer.weight, gain = gain)
    nn.init.zeros_(layer.bias)
    return layer

def explained_variance(y_pred: Tensor, y_true: Tensor) -> float:
    var_y = y_true.var()
    return 0. if var_y < 1e-8 else float(1. - (y_true - y_pred).var() / var_y)

# observation normalizer

class RunningMeanStd:
    def __init__(self, shape: tuple[int, ...], eps: float = 1e-4):
        self.mean = np.zeros(shape, dtype = np.float64)
        self.var = np.ones(shape, dtype = np.float64)
        self.count = eps

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype = np.float64)
        b_mean, b_var, b_count = x.mean(axis = 0), x.var(axis = 0), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean = self.mean + delta * b_count / tot
        self.var = (self.var * self.count + b_var * b_count + (delta ** 2) * self.count * b_count / tot) / tot
        self.count = tot

    def normalize(self, x: np.ndarray, clip: float = 10.) -> np.ndarray:
        out = (x - self.mean.astype(np.float32)) / np.sqrt(self.var.astype(np.float32) + 1e-8)
        return np.clip(out, -clip, clip).astype(np.float32)

    def state_dict(self) -> dict:
        return dict(mean = self.mean.tolist(), var = self.var.tolist(), count = float(self.count))

    def load_state_dict(self, state: dict):
        self.mean = np.array(state['mean'], dtype = np.float64)
        self.var = np.array(state['var'], dtype = np.float64)
        self.count = float(state['count'])

# environment wrapper

class LoNGWalkerWrapper(gym.Wrapper):
    """Official Walker2d-v5 decomposed into dense stability + sparse final-window displacement."""

    def __init__(
        self,
        env: gym.Env,
        max_steps: int = 500,
        final_window_steps: int = 50,
        stab_scale: float = 0.04,
        nav_scale: float = 1.0,
        x_offset: float = 2.0,
    ):
        super().__init__(env)
        self.max_steps = max_steps
        self.final_window_steps = final_window_steps
        self.stab_scale = stab_scale
        self.nav_scale = nav_scale
        self.x_offset = x_offset
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape = (PRIV_OBS_DIM,), dtype = np.float32)
        self._step_count = 0
        self._x_pos = 0.
        self._ep_native_return = 0.

    def _pack_obs(self, obs: np.ndarray, x_pos: float) -> np.ndarray:
        rem = max(0., (self.max_steps - self._step_count) / max(1, self.max_steps))
        return np.concatenate([np.asarray(obs, dtype = np.float32), np.array([x_pos / 10., rem], dtype = np.float32)])

    def reset(self, *, seed = None, options = None):
        obs, info = self.env.reset(seed = seed, options = options)
        self._step_count = 0
        self._x_pos = 0.
        self._ep_native_return = 0.
        return self._pack_obs(obs, 0.), info

    def step(self, action):
        act = np.clip(np.asarray(action, dtype = np.float64), -1., 1.)
        obs, native_r, terminated, truncated, info = self.env.step(act)
        self._step_count += 1
        self._x_pos = float(info.get('x_position', 0.))
        self._ep_native_return += float(native_r)

        if self._step_count >= self.max_steps and not terminated:
            truncated = True

        torso_angle = float(obs[1])
        r_survive = float(info.get('reward_survive', 0. if terminated else 1.))
        r_stab = self.stab_scale * (r_survive - 0.5 * (torso_angle ** 2) - 0.02 * float(np.sum(act * act)))

        in_final_win = (self._step_count > self.max_steps - self.final_window_steps) and not terminated
        r_nav = self.nav_scale * max(0., self._x_pos + self.x_offset) / float(self.final_window_steps) if in_final_win else 0.

        out_info = dict(
            r_stab = float(r_stab),
            r_nav = float(r_nav),
            r_native = float(native_r * 0.02),
            ep_native_return = float(self._ep_native_return),
            x_pos = float(self._x_pos),
            fell = bool(terminated),
            ep_steps = int(self._step_count),
            torso_angle = float(torso_angle),
            torso_z = float(obs[0]),
        )
        return self._pack_obs(obs, self._x_pos), float(native_r), terminated, truncated, out_info

def make_walker_env(max_steps: int = 500, final_window_steps: int = 50):
    return LoNGWalkerWrapper(gym.make('Walker2d-v5', max_episode_steps = max_steps), max_steps = max_steps, final_window_steps = final_window_steps)

# networks

def make_mlp(in_dim: int, hidden_dims: tuple[int, ...]) -> Sequential:
    layers = []
    for h in hidden_dims:
        layers.extend((ortho_init(Linear(in_dim, h)), ELU()))
        in_dim = h
    return Sequential(*layers)

class Actor(Module):
    def __init__(self, obs_dim: int = OBS_DIM, action_dim: int = ACTION_DIM, hidden_dims: tuple[int, ...] = (128, 128), init_std: float = 0.65):
        super().__init__()
        self.trunk = make_mlp(obs_dim, hidden_dims)
        self.mean_head = ortho_init(Linear(hidden_dims[-1], action_dim), gain = 0.01)
        self.log_std = nn.Parameter(torch.full((action_dim,), math.log(init_std)))

    def dist(self, obs: Tensor) -> Normal:
        mean = torch.tanh(self.mean_head(self.trunk(obs)))
        return Normal(mean, self.log_std.clamp(-2.5, 0.3).exp())

    @torch.no_grad()
    def act(self, obs: Tensor, deterministic: bool = False) -> tuple[Tensor, Tensor]:
        dist = self.dist(obs)
        action = dist.mean if deterministic else dist.sample()
        return action, dist.log_prob(action).sum(dim = -1)

class Critic(Module):
    def __init__(self, obs_dim: int, hidden_dims: tuple[int, ...] = (128, 128), out_gain: float = 0.):
        super().__init__()
        self.net = Sequential(*make_mlp(obs_dim, hidden_dims), ortho_init(Linear(hidden_dims[-1], 1), gain = out_gain))

    def forward(self, obs: Tensor) -> Tensor:
        return self.net(obs).squeeze(-1)

# evaluation

@torch.no_grad()
def evaluate_policy(
    actor: Actor,
    obs_rms: RunningMeanStd,
    device: torch.device,
    num_episodes: int = 64,
    seed: int = 50_000,
    max_steps: int = 500,
    final_window_steps: int = 50,
    collect_trajectories: bool = False,
) -> dict:
    actor.eval()
    env = make_walker_env(max_steps = max_steps, final_window_steps = final_window_steps)
    returns, xs, fell_list, ep_lens, avg_abs_angle, trajs = [], [], [], [], [], []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed = seed + ep)
        path = [[0., float(obs[0]), float(obs[1])]] if (collect_trajectories and ep < 16) else None
        ep_angles = []

        while True:
            obs_t = torch.from_numpy(obs_rms.normalize(obs[:OBS_DIM])).unsqueeze(0).to(device)
            act_t, _ = actor.act(obs_t, deterministic = True)
            obs, _, term, trunc, info = env.step(act_t[0].cpu().numpy())
            ep_angles.append(abs(info['torso_angle']))
            if exists(path):
                path.append([info['x_pos'], info['torso_z'], info['torso_angle']])

            if term or trunc:
                returns.append(info['ep_native_return'])
                xs.append(info['x_pos'])
                fell_list.append(float(info['fell']))
                ep_lens.append(info['ep_steps'])
                avg_abs_angle.append(float(np.mean(ep_angles)))
                if exists(path):
                    trajs.append(dict(
                        seed = seed + ep,
                        native_return = info['ep_native_return'],
                        x_pos = info['x_pos'],
                        fell = info['fell'],
                        ep_steps = info['ep_steps'],
                        path = path,
                    ))
                break

    env.close()
    actor.train()

    ret_arr, x_arr = np.array(returns), np.array(xs)
    out = dict(
        n = num_episodes,
        native_return_mean = float(ret_arr.mean()),
        native_return_std = float(ret_arr.std()),
        x_pos_mean = float(x_arr.mean()),
        x_pos_std = float(x_arr.std()),
        fall_rate = float(np.mean(fell_list)),
        survive_rate = float(1. - np.mean(fell_list)),
        mean_steps = float(np.mean(ep_lens)),
        mean_abs_angle = float(np.mean(avg_abs_angle)),
        per_ep_return = returns,
        per_ep_x = xs,
        per_ep_fell = fell_list,
    )
    if collect_trajectories:
        out['trajectories'] = trajs
    return out

# training

def main(
    mode: str = 'horizon_split',
    out_dir: str = 'runs/walker_suite/horizon_split',
    seed: int = 42,
    total_steps: int = 1_200_000,
    num_envs: int = 16,
    rollout_steps: int = 64,
    epochs: int = 5,
    num_minibatches: int = 4,
    lr: float = 5e-4,
    lr_end: float = 5e-5,
    critic_lr: float = 1e-3,
    eps_clip: float = 0.2,
    value_clip_scale: float = 0.5,
    entropy_coef: float = 0.005,
    max_grad_norm: float = 1.0,
    actor_loss_type: str = 'ppo',
    finite_time_gae: bool = False,
    max_steps: int = 500,
    final_window_steps: int = 50,
    eval_every_updates: int = 300,
    log_every_updates: int = 300,
    num_threads: int = 2,
):
    assert mode in MODE_PRESETS, f'unknown mode {mode!r}'
    assert actor_loss_type in ACTOR_LOSS_FNS, f'unknown actor_loss_type {actor_loss_type!r}'
    preset = MODE_PRESETS[mode]
    actor_loss_fn = ACTOR_LOSS_FNS[actor_loss_type]
    is_dual = preset['critics'] == 2

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)
    device = torch.device('cpu')

    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)

    steps_per_update = num_envs * rollout_steps
    num_updates = max(1, total_steps // steps_per_update)

    config = dict(
        mode = mode, preset = preset, seed = seed, total_steps = total_steps,
        num_updates = num_updates, num_envs = num_envs, rollout_steps = rollout_steps,
        epochs = epochs, num_minibatches = num_minibatches, lr = lr, lr_end = lr_end,
        critic_lr = critic_lr, eps_clip = eps_clip, value_clip_scale = value_clip_scale,
        entropy_coef = entropy_coef, actor_loss_type = actor_loss_type,
        finite_time_gae = finite_time_gae, max_steps = max_steps,
        final_window_steps = final_window_steps,
    )
    (out_path / 'config.json').write_text(json.dumps(config, indent = 2))

    vec_env = AsyncVectorEnv(
        [lambda: make_walker_env(max_steps = max_steps, final_window_steps = final_window_steps) for _ in range(num_envs)],
        autoreset_mode = AutoresetMode.SAME_STEP,
    )

    obs_rms = RunningMeanStd((OBS_DIM,))
    actor = Actor(OBS_DIM, ACTION_DIM).to(device)
    opt_actor = torch.optim.Adam(actor.parameters(), lr = lr)

    if is_dual:
        stab_critic = Critic(OBS_DIM).to(device)
        nav_critic = Critic(PRIV_OBS_DIM).to(device)
        single_critic = None
        critics = (stab_critic, nav_critic)
    else:
        stab_critic = nav_critic = None
        single_critic = Critic(PRIV_OBS_DIM).to(device)
        critics = (single_critic,)

    opt_critic = torch.optim.Adam([p for c in critics for p in c.parameters()], lr = critic_lr)

    obs, _ = vec_env.reset(seed = seed)
    obs_rms.update(obs[:, :OBS_DIM])

    train_csv, eval_csv = out_path / 'train.csv', out_path / 'eval.csv'
    train_csv.write_text('update,env_steps,tr_ret,tr_x,tr_fall,tr_len,ev_stab,ev_nav,std,wall_s\n')
    eval_csv.write_text('update,env_steps,native_ret,x_pos,fall_rate,mean_steps,abs_angle,wall_s\n')

    rec_ret, rec_x, rec_fall, rec_len = [], [], [], []
    t_start = time.time()
    print(f'[{mode}|s{seed}] Walker2d-v5 steps={total_steps:,} ({num_updates} upd) gamma={preset["gamma"]} lam={preset["lam"]} combine={preset["combine"]}', flush = True)

    def norm_priv(raw: np.ndarray) -> np.ndarray:
        out = raw.copy()
        out[..., :OBS_DIM] = obs_rms.normalize(raw[..., :OBS_DIM])
        return out

    def eval_critics(priv_obs: Tensor, group_dim: int = -2) -> Tensor:
        if is_dual:
            return torch.stack((stab_critic(priv_obs[..., :OBS_DIM]), nav_critic(priv_obs)), dim = group_dim)
        return single_critic(priv_obs)

    for update in range(1, num_updates + 1):
        lr_scale = (lr_end / lr) ** ((update - 1) / max(1, num_updates - 1))
        for pg in opt_actor.param_groups:
            pg['lr'] = lr * lr_scale
        for pg in opt_critic.param_groups:
            pg['lr'] = critic_lr * lr_scale

        buf_obs = np.zeros((num_envs, rollout_steps, PRIV_OBS_DIM), dtype = np.float32)
        buf_next_obs = np.zeros((num_envs, rollout_steps, PRIV_OBS_DIM), dtype = np.float32)
        buf_act = np.zeros((num_envs, rollout_steps, ACTION_DIM), dtype = np.float32)
        buf_lp = np.zeros((num_envs, rollout_steps), dtype = np.float32)
        buf_r_stab = np.zeros((num_envs, rollout_steps), dtype = np.float32)
        buf_r_nav = np.zeros((num_envs, rollout_steps), dtype = np.float32)
        buf_r_nat = np.zeros((num_envs, rollout_steps), dtype = np.float32)
        buf_term = np.zeros((num_envs, rollout_steps), dtype = np.bool_)
        buf_trunc = np.zeros((num_envs, rollout_steps), dtype = np.bool_)

        for t in range(rollout_steps):
            obs_norm = norm_priv(obs)
            buf_obs[:, t] = obs_norm
            act_t, lp_t = actor.act(torch.from_numpy(obs_norm[:, :OBS_DIM]).to(device))
            act_np = act_t.cpu().numpy()

            next_obs, _, term, trunc, info = vec_env.step(act_np)
            done = term | trunc

            true_next = next_obs.copy()
            if done.any() and 'final_obs' in info:
                for i in np.flatnonzero(done):
                    if exists(info['final_obs'][i]):
                        true_next[i] = info['final_obs'][i]

            obs_rms.update(true_next[:, :OBS_DIM])
            buf_next_obs[:, t] = norm_priv(true_next)
            buf_act[:, t] = act_np
            buf_lp[:, t] = lp_t.cpu().numpy()
            buf_term[:, t] = term
            buf_trunc[:, t] = trunc

            final_info, has_final = info.get('final_info'), info.get('_final_info')
            for i in range(num_envs):
                src = final_info if (done[i] and exists(final_info) and (not exists(has_final) or has_final[i])) else info
                buf_r_stab[i, t] = float(src['r_stab'][i])
                buf_r_nav[i, t] = float(src['r_nav'][i])
                buf_r_nat[i, t] = float(src['r_native'][i])
                if src is final_info:
                    rec_ret.append(float(src['ep_native_return'][i]))
                    rec_x.append(float(src['x_pos'][i]))
                    rec_fall.append(float(src['fell'][i]))
                    rec_len.append(float(src['ep_steps'][i]))

            obs = next_obs

        if len(rec_ret) > 1024:
            rec_ret, rec_x, rec_fall, rec_len = rec_ret[-256:], rec_x[-256:], rec_fall[-256:], rec_len[-256:]

        obs_t = torch.from_numpy(buf_obs).to(device)
        next_obs_t = torch.from_numpy(buf_next_obs).to(device)
        act_t = torch.from_numpy(buf_act).to(device)
        old_lp_t = torch.from_numpy(buf_lp).to(device)
        r_stab_t = torch.from_numpy(buf_r_stab).to(device)
        r_nav_t = torch.from_numpy(buf_r_nav).to(device)
        r_nat_t = torch.from_numpy(buf_r_nat).to(device)
        term_t = torch.from_numpy(buf_term).to(device)
        trunc_t = torch.from_numpy(buf_trunc).to(device)
        nav_term_t, nav_trunc_t = term_t | trunc_t, torch.zeros_like(trunc_t)

        # batched multi-horizon gae

        with torch.no_grad():
            old_v = eval_critics(obs_t)
            next_v = eval_critics(next_obs_t)

            if is_dual:
                rewards = torch.stack((r_stab_t, r_nav_t), dim = 1)
                lane_term = torch.stack((term_t, nav_term_t), dim = 1)
                lane_trunc = torch.stack((trunc_t, nav_trunc_t), dim = 1)
            else:
                rewards = r_nat_t if preset['native'] else (r_stab_t + r_nav_t)
                lane_term = term_t if preset['native'] else nav_term_t
                lane_trunc = trunc_t if preset['native'] else nav_trunc_t

            gae = calc_gae(
                rewards,
                old_v,
                next_values = next_v,
                terminated = lane_term,
                truncated = lane_trunc,
                gamma = preset['gamma'],
                lam = preset['lam'],
                group_dim = 1,
                finite_time = finite_time_gae,
                use_accelerated = False,
                return_advantages = True,
            )

            if is_dual:
                ev_s = explained_variance(old_v[:, 0], gae.returns[:, 0])
                ev_n = explained_variance(old_v[:, 1], gae.returns[:, 1])
                v_clip = tuple(float(value_clip_scale * max(1., gae.returns[:, i].std().item())) for i in range(2))
            else:
                ev_s = ev_n = explained_variance(old_v, gae.returns)
                v_clip = float(value_clip_scale * max(1., gae.returns.std().item()))

        total_batch = num_envs * rollout_steps
        mb_size = total_batch // num_minibatches

        flat_obs = rearrange(obs_t, 'b n d -> (b n) d')
        flat_act = rearrange(act_t, 'b n a -> (b n) a')
        flat_old_lp = rearrange(old_lp_t, 'b n -> (b n)')

        if is_dual:
            flat_old_v = rearrange(old_v, 'b g n -> (b n) g')
            flat_ret = rearrange(gae.returns, 'b g n -> (b n) g')
            flat_adv = rearrange(gae.advantages, 'b g n -> (b n) g')
        else:
            flat_old_v = rearrange(old_v, 'b n -> (b n)')
            flat_ret = rearrange(gae.returns, 'b n -> (b n)')
            flat_adv = rearrange(gae.advantages, 'b n -> (b n)')

        for _ in range(epochs):
            perm = torch.randperm(total_batch, device = device)
            for start in range(0, total_batch, mb_size):
                idx = perm[start:start + mb_size]
                mb_obs = flat_obs[idx]

                dist = actor.dist(mb_obs[:, :OBS_DIM])
                new_lp = dist.log_prob(flat_act[idx]).sum(dim = -1)
                entropy = dist.entropy().sum(dim = -1).mean()

                # actor update - grouped_actor_loss toggles 'loss' (LoNG) vs 'advantage'

                if is_dual:
                    policy_loss = grouped_actor_loss(
                        new_lp,
                        flat_old_lp[idx],
                        flat_adv[idx],
                        actor_loss_fn = actor_loss_fn,
                        combine = preset['combine'],
                        group_dim = -1,
                        normalize_advantages = True,
                        eps_clip = eps_clip,
                    ).mean()
                else:
                    policy_loss = actor_loss_fn(
                        new_lp,
                        flat_old_lp[idx],
                        flat_adv[idx],
                        eps_clip = eps_clip,
                        normalize_advantages = True,
                    ).mean()

                opt_actor.zero_grad(set_to_none = True)
                (policy_loss - entropy_coef * entropy).backward()
                nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
                opt_actor.step()

                # critic update - batched per-lane clip, independent grad norms

                pred_v = eval_critics(mb_obs, group_dim = -1)
                v_loss = len(critics) * clipped_value_loss_fn(pred_v, flat_old_v[idx], flat_ret[idx], clip = v_clip, group_dim = -1)

                opt_critic.zero_grad(set_to_none = True)
                v_loss.backward()
                for critic in critics:
                    nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                opt_critic.step()

        env_steps = update * steps_per_update
        wall_s = time.time() - t_start
        win = 64
        tr_r = float(np.mean(rec_ret[-win:])) if rec_ret else 0.
        tr_x = float(np.mean(rec_x[-win:])) if rec_x else 0.
        tr_f = float(np.mean(rec_fall[-win:])) if rec_fall else 0.
        tr_l = float(np.mean(rec_len[-win:])) if rec_len else 0.
        std_val = float(actor.log_std.clamp(-2.5, 0.3).exp().mean().item())

        with open(train_csv, 'a') as f:
            f.write(f'{update},{env_steps},{tr_r:.2f},{tr_x:.3f},{tr_f:.4f},{tr_l:.1f},{ev_s:.4f},{ev_n:.4f},{std_val:.4f},{wall_s:.1f}\n')

        if update % log_every_updates == 0 or update == 1 or update == num_updates:
            print(
                f'[{mode}|s{seed}] upd {update:4d}/{num_updates} | {env_steps/1e6:4.2f}M | '
                f'ret {tr_r:+7.1f} x {tr_x:+5.2f}m fall {tr_f*100:4.1f}% len {tr_l:5.1f} | '
                f'ev ({ev_s:+.2f},{ev_n:+.2f}) std {std_val:.2f} | {wall_s:5.1f}s',
                flush = True,
            )

        if update % eval_every_updates == 0 or update == num_updates:
            is_final = (update == num_updates)
            ev = evaluate_policy(
                actor, obs_rms, device,
                num_episodes = 100 if is_final else 32,
                seed = 50_000,
                max_steps = max_steps,
                final_window_steps = final_window_steps,
                collect_trajectories = is_final,
            )
            with open(eval_csv, 'a') as f:
                f.write(
                    f'{update},{env_steps},{ev["native_return_mean"]:.2f},{ev["x_pos_mean"]:.3f},'
                    f'{ev["fall_rate"]:.4f},{ev["mean_steps"]:.1f},{ev["mean_abs_angle"]:.4f},{wall_s:.1f}\n'
                )
            print(
                f'  >>> EVAL [{mode}|s{seed}] {env_steps/1e6:4.2f}M | '
                f'OFFICIAL RET {ev["native_return_mean"]:+7.1f} | X {ev["x_pos_mean"]:+5.2f}m | '
                f'FALL {ev["fall_rate"]*100:4.1f}% | steps {ev["mean_steps"]:5.1f} | |ang| {ev["mean_abs_angle"]:.3f}',
                flush = True,
            )
            if is_final:
                (out_path / 'final_eval.json').write_text(json.dumps(ev, indent = 2))

    vec_env.close()
    ckpt = dict(actor = actor.state_dict(), obs_rms = obs_rms.state_dict(), config = config)
    if is_dual:
        ckpt.update(stab_critic = stab_critic.state_dict(), nav_critic = nav_critic.state_dict())
    else:
        ckpt.update(single_critic = single_critic.state_dict())
    torch.save(ckpt, out_path / 'final_ckpt.pt')
    print(f'[{mode}|s{seed}] DONE in {time.time() - t_start:.1f}s -> {out_path.resolve()}', flush = True)


if __name__ == '__main__':
    fire.Fire(main)
