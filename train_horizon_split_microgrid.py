# /// script
# dependencies = [
#   "assoc-scan>=0.0.6",
#   "einops>=0.8.0",
#   "einx>=0.4.3",
#   "fire",
#   "numpy",
#   "torch>=2.5",
#   "torch-einops-utils>=0.2.10",
# ]
# ///
"""
3-horizon split PPO on a coupled 3-timescale stochastic microgrid using x-ppo.

Three timescales coupled through a shared AC power bus:
- short  (tau ~ 4-6 steps):    primary frequency regulation under stochastic storm bursts
- medium (48 steps x 10):      ramp-limited buffer arbitrage into heavy-tailed price spikes
- long   (480 steps x 1):      slow storage end-of-day reserve target (sparse final 48 steps)

Usage:
    python train_horizon_split_microgrid.py                         # default side-by-side comparison (~50s)
    python train_horizon_split_microgrid.py --mode verify           # analytic oracle horizon check
    python train_horizon_split_microgrid.py --mode horizon_split_3 --seed 42
    python train_horizon_split_microgrid.py --mode single_long --seed 42
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fire
import numpy as np
import torch
from einops import rearrange
from torch import Tensor, nn, stack
from torch.distributions import Normal
from torch.nn import ELU, Linear, Module, ModuleList, Sequential

from x_ppo import (
    calc_gae,
    clipped_value_loss_fn,
    grouped_actor_loss,
    hpo_actor_loss,
    ppo_actor_loss,
    spo_actor_loss
)

# constants

ACTOR_LOSS_FNS = dict(
    ppo = ppo_actor_loss,
    spo = spo_actor_loss,
    hpo = hpo_actor_loss
)

MODE_PRESETS = dict(
    horizon_split_3     = dict(critics = 3, gamma = (0.75, 0.96, 0.998),   lam = (0.80, 0.95, 0.98), combine = 'loss'),
    horizon_split_3_adv = dict(critics = 3, gamma = (0.75, 0.96, 0.998),   lam = (0.80, 0.95, 0.98), combine = 'advantage'),
    two_sm_l            = dict(critics = 2, gamma = (0.96, 0.998),         lam = (0.95, 0.98),       combine = 'loss', merge = 'sm_l'),
    two_s_ml            = dict(critics = 2, gamma = (0.75, 0.998),         lam = (0.80, 0.98),       combine = 'loss', merge = 's_ml'),
    three_short         = dict(critics = 3, gamma = (0.75, 0.75, 0.75),    lam = (0.80, 0.80, 0.80), combine = 'loss'),
    three_med           = dict(critics = 3, gamma = (0.96, 0.96, 0.96),    lam = (0.95, 0.95, 0.95), combine = 'loss'),
    three_common        = dict(critics = 3, gamma = (0.99, 0.99, 0.99),    lam = (0.95, 0.95, 0.95), combine = 'loss'),
    three_long          = dict(critics = 3, gamma = (0.998, 0.998, 0.998), lam = (0.98, 0.98, 0.98), combine = 'loss'),
    single_short        = dict(critics = 1, gamma = 0.75,                  lam = 0.80,               combine = 'single'),
    single_med          = dict(critics = 1, gamma = 0.96,                  lam = 0.95,               combine = 'single'),
    single_common       = dict(critics = 1, gamma = 0.99,                  lam = 0.95,               combine = 'single'),
    single_0995         = dict(critics = 1, gamma = 0.995,                 lam = 0.97,               combine = 'single'),
    single_long         = dict(critics = 1, gamma = 0.998,                 lam = 0.98,               combine = 'single')
)

COMPARE_MODES = (
    'single_short',
    'single_med',
    'single_common',
    'single_long',
    'two_s_ml',
    'horizon_split_3'
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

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

def parse_weights(val) -> tuple[float, ...]:
    seq = val if isinstance(val, (tuple, list)) else str(val).split(',')
    weights = tuple(float(x) for x in seq)
    assert len(weights) == 3, f'expected 3 reward weights, got {weights}'
    return weights

# environment

class VecMicrogrid3H:
    """Vectorized 3-timescale stochastic microgrid coupled through a shared AC bus."""

    obs_dim = 15
    action_dim = 3  # (u_fast_inverter, u_med_ramp, u_long_ramp)

    def __init__(
        self,
        num_envs: int = 64,
        max_steps: int = 480,
        med_period: int = 48,
        med_window: int = 6,
        long_window: int = 48,
        seed: int = 0
    ):
        self.num_envs = num_envs
        self.max_steps = max_steps
        self.med_period = med_period
        self.med_window = med_window
        self.long_window = long_window
        self.num_med_cycles = max_steps // med_period
        self.rng = np.random.default_rng(seed)

        zeros = lambda: np.zeros(num_envs, dtype = np.float64)

        self.freq = zeros()
        self.load_dist = zeros()
        self.storm_amp = np.ones(num_envs, dtype = np.float64)

        self.e_med = zeros()
        self.med_target = zeros()
        self.med_price = np.ones(num_envs, dtype = np.float64)

        self.e_long = zeros()
        self.long_target = np.ones(num_envs, dtype = np.float64)

        self.step_count = np.zeros(num_envs, dtype = np.int32)
        self.ep_r_short = zeros()
        self.ep_r_med = zeros()
        self.ep_r_long = zeros()
        self.ep_abs_freq = zeros()
        self.ep_med_err = zeros()
        self.ep_med_count = zeros()

        self.reset()

    def _sample_med_cycle(self, idx: np.ndarray):
        k = len(idx)
        hi = self.rng.uniform(0.75, 0.98, size = k)
        lo = self.rng.uniform(0.02, 0.25, size = k)

        self.med_target[idx] = np.where(self.e_med[idx] < 0.5, hi, lo)

        # heavy-tailed price spikes: 75% normal (0.3), 25% spike (3.1), mean 1.0

        self.med_price[idx] = np.where(self.rng.random(k) < 0.25, 3.1, 0.3)

    def _reset_indices(self, idx: np.ndarray):
        k = len(idx)
        if k == 0:
            return

        self.freq[idx] = self.rng.normal(0., 0.2, size = k)
        self.load_dist[idx] = self.rng.normal(0., 0.5, size = k)
        self.storm_amp[idx] = 1.

        self.e_med[idx] = self.rng.uniform(0.2, 0.8, size = k)
        self._sample_med_cycle(idx)

        self.e_long[idx] = 0.
        self.long_target[idx] = self.rng.choice((-0.85, 0.85), size = k)

        self.step_count[idx] = 0
        self.ep_r_short[idx] = 0.
        self.ep_r_med[idx] = 0.
        self.ep_r_long[idx] = 0.
        self.ep_abs_freq[idx] = 0.
        self.ep_med_err[idx] = 0.
        self.ep_med_count[idx] = 0.

    def reset(self, seed: int | None = None) -> np.ndarray:
        if exists(seed):
            self.rng = np.random.default_rng(seed)

        self._reset_indices(np.arange(self.num_envs))
        return self._obs()

    def _obs(self) -> np.ndarray:
        m_step = self.step_count % self.med_period
        m_rem = (self.med_period - m_step) / float(self.med_period)
        in_m_win = (m_step >= self.med_period - self.med_window).astype(np.float64)

        ep_rem = (self.max_steps - self.step_count) / float(self.max_steps)
        in_l_win = (self.step_count >= self.max_steps - self.long_window).astype(np.float64)

        obs = np.stack((
            np.clip(self.freq, -3., 3.),
            np.clip(self.load_dist, -3., 3.),
            np.log1p(self.storm_amp),
            np.tanh(self.freq * 2.),
            self.e_med * 2. - 1.,
            self.med_target * 2. - 1.,
            self.med_target - self.e_med,
            (self.med_price - 1.) / 1.5,
            m_rem,
            in_m_win,
            self.e_long,
            self.long_target,
            self.long_target - self.e_long,
            ep_rem,
            in_l_win
        ), axis = -1)

        return obs.astype(np.float32)

    def step(self, actions: np.ndarray):
        act = np.clip(np.asarray(actions, dtype = np.float64), -1., 1.)
        u_fast, u_med, u_long = act[:, 0], act[:, 1], act[:, 2]

        # short: regime-switching storm bursts (~8-step regime) + shared AC bus coupling

        switch = self.rng.random(self.num_envs) < (1. / 8.)
        next_storm = np.where(self.rng.random(self.num_envs) < 0.30, 2.2, 0.4)
        self.storm_amp = np.where(switch, next_storm, self.storm_amp)

        shock = self.rng.normal(0., 0.65 * self.storm_amp, size = self.num_envs)
        self.load_dist = 0.72 * self.load_dist + shock

        bus_imbalance = u_fast - 0.45 * u_med - 0.30 * u_long - self.load_dist
        self.freq = 0.70 * self.freq + 0.55 * bus_imbalance

        # medium & long: ramp-limited storage (35+ and 354+ steps for full excursion)

        self.e_med = np.clip(self.e_med + 0.022 * u_med, 0., 1.)
        self.e_long = np.clip(self.e_long + 0.0024 * u_long, -1., 1.)

        self.step_count += 1
        time_limit = self.step_count >= self.max_steps

        # rewards (~10.0 expected max episodic scale per horizon)

        freq_err = np.abs(self.freq)
        freq_trip = (freq_err > 1.5).astype(np.float64)
        r_short = (-0.5 * np.minimum(freq_err ** 2, 4.) - 1.5 * freq_trip - 0.05 * (u_fast ** 2)) * (10. / self.max_steps)

        step_in_m = ((self.step_count - 1) % self.med_period) + 1
        in_m_win = step_in_m > (self.med_period - self.med_window)
        med_err = np.abs(self.e_med - self.med_target)
        med_payoff = self.med_price * (0.3 * np.maximum(0., 1. - med_err / 0.5) + 0.7 * np.exp(-0.5 * (med_err / 0.10) ** 2))
        r_med = np.where(in_m_win, med_payoff * (10. / (self.num_med_cycles * self.med_window)), 0.)

        in_l_win = self.step_count > (self.max_steps - self.long_window)
        long_err = np.abs(self.e_long - self.long_target)
        long_payoff = 0.4 * np.maximum(0., 1. - long_err / 1.2) + 0.6 * np.exp(-0.5 * (long_err / 0.15) ** 2)
        r_long = np.where(in_l_win, 10. * long_payoff / self.long_window, 0.)

        self.ep_r_short += r_short
        self.ep_r_med += r_med
        self.ep_r_long += r_long
        self.ep_abs_freq += freq_err
        self.ep_med_err += np.where(in_m_win, med_err, 0.)
        self.ep_med_count += in_m_win.astype(np.float64)

        m_end = (self.step_count % self.med_period == 0) & (~time_limit)
        if m_end.any():
            self._sample_med_cycle(np.flatnonzero(m_end))

        true_next_obs = self._obs()
        finished = []

        if time_limit.any():
            done_idx = np.flatnonzero(time_limit)

            for i in done_idx:
                finished.append(dict(
                    ep_r_short = float(self.ep_r_short[i]),
                    ep_r_med = float(self.ep_r_med[i]),
                    ep_r_long = float(self.ep_r_long[i]),
                    ep_total = float(self.ep_r_short[i] + self.ep_r_med[i] + self.ep_r_long[i]),
                    mean_abs_freq = float(self.ep_abs_freq[i] / self.max_steps),
                    mean_med_err = float(self.ep_med_err[i] / max(1., self.ep_med_count[i])),
                    final_long_err = float(np.abs(self.e_long[i] - self.long_target[i]))
                ))

            self._reset_indices(done_idx)

        info = dict(
            r_short = r_short.astype(np.float32),
            r_med = r_med.astype(np.float32),
            r_long = r_long.astype(np.float32),
            true_next_obs = true_next_obs,
            finished = finished
        )

        return self._obs(), time_limit, info

# oracle verification

def verify_oracle():
    specs = (
        ('Random policy',           False, False, 0.,      False, 0.),
        ('Oracle Short only',       True,  False, 0.,      False, 0.),
        ('Oracle Med (last 10st)',  True,  True,  10 / 48, False, 0.),
        ('Oracle Med (full)',       True,  True,  1.,      False, 0.),
        ('Oracle Long (last 60st)', True,  False, 0.,      True,  60 / 480),
        ('Oracle Long (full)',      True,  False, 0.,      True,  1.),
        ('Oracle ALL 3',            True,  True,  1.,      True,  1.)
    )

    for name, use_s, use_m, m_th, use_l, l_th in specs:
        env = VecMicrogrid3H(num_envs = 128, seed = 50_000)
        finished = []

        for _ in range(env.max_steps):
            if name == 'Random policy':
                act = env.rng.uniform(-1., 1., size = (128, 3))
            else:
                m_rem = (env.med_period - (env.step_count % env.med_period)) / float(env.med_period)
                ep_rem = (env.max_steps - env.step_count) / float(env.max_steps)

                u_m = np.where(use_m & (m_rem <= m_th), np.clip((env.med_target - env.e_med) / 0.022, -1., 1.), 0.)
                u_l = np.where(use_l & (ep_rem <= l_th), np.clip((env.long_target - env.e_long) / 0.0024, -1., 1.), 0.)
                u_f = np.clip(0.45 * u_m + 0.30 * u_l + 0.72 * env.load_dist - 1.27 * env.freq, -1., 1.) if use_s else np.zeros(128)
                act = np.stack((u_f, u_m, u_l), axis = -1)

            _, _, info = env.step(act)
            finished.extend(info['finished'])

        avg = lambda k: float(np.mean([e[k] for e in finished]))
        print(
            f'{name:24s} | TOT={avg("ep_total"):+6.2f} '
            f'(S={avg("ep_r_short"):+5.2f}[|f|={avg("mean_abs_freq"):.2f}] '
            f'M={avg("ep_r_med"):5.2f}[err={avg("mean_med_err"):.2f}] '
            f'L={avg("ep_r_long"):5.2f}[err={avg("final_long_err"):.2f}])'
        )

# networks

def make_mlp(in_dim: int, hidden_dims: tuple[int, ...]) -> Sequential:
    layers = []
    for dim in hidden_dims:
        layers.extend((ortho_init(Linear(in_dim, dim)), ELU()))
        in_dim = dim
    return Sequential(*layers)

class Actor(Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: tuple[int, ...] = (64, 64), init_std: float = 0.6):
        super().__init__()
        self.trunk = make_mlp(obs_dim, hidden_dims)
        self.mean_head = ortho_init(Linear(hidden_dims[-1], action_dim), gain = 0.01)
        self.log_std = nn.Parameter(torch.full((action_dim,), math.log(init_std)))

    def dist(self, obs: Tensor) -> Normal:
        mean = self.mean_head(self.trunk(obs)).tanh()
        std = self.log_std.clamp(-2.5, 0.3).exp()
        return Normal(mean, std)

    @torch.no_grad()
    def act(self, obs: Tensor, deterministic: bool = False) -> tuple[Tensor, Tensor]:
        dist = self.dist(obs)
        action = dist.mean if deterministic else dist.sample()
        return action, dist.log_prob(action).sum(dim = -1)

class Critic(Module):
    def __init__(self, obs_dim: int, hidden_dims: tuple[int, ...] = (64, 64), out_gain: float = 0.):
        super().__init__()
        self.net = Sequential(*make_mlp(obs_dim, hidden_dims), ortho_init(Linear(hidden_dims[-1], 1), gain = out_gain))

    def forward(self, obs: Tensor) -> Tensor:
        return self.net(obs).squeeze(-1)

# evaluation

@torch.no_grad()
def evaluate_policy(actor: Actor, device: torch.device, num_episodes: int = 256, seed: int = 50_000) -> dict:
    actor.eval()
    env = VecMicrogrid3H(num_envs = num_episodes, seed = seed)
    obs = env.reset(seed = seed)
    finished = []

    for _ in range(env.max_steps):
        act_t, _ = actor.act(torch.from_numpy(obs).to(device), deterministic = True)
        obs, _, info = env.step(act_t.cpu().numpy())
        finished.extend(info['finished'])

    actor.train()

    avg = lambda k: float(np.mean([e[k] for e in finished]))
    return dict(
        n = len(finished),
        total = avg('ep_total'),
        total_std = float(np.std([e['ep_total'] for e in finished])),
        r_short = avg('ep_r_short'),
        r_med = avg('ep_r_med'),
        r_long = avg('ep_r_long'),
        abs_freq = avg('mean_abs_freq'),
        med_err = avg('mean_med_err'),
        long_err = avg('final_long_err')
    )

# training

def pack_lane_rewards(rewards_all: Tensor, preset: dict, weights: tuple[float, ...]) -> Tensor:
    r_s, r_m, r_l = rewards_all.unbind(dim = 1)
    w_s, w_m, w_l = weights

    if preset['critics'] == 3:
        return rewards_all

    if preset['critics'] == 2:
        if preset['merge'] == 'sm_l':
            return stack((w_s * r_s + w_m * r_m, w_l * r_l), dim = 1)

        return stack((w_s * r_s, w_m * r_m + w_l * r_l), dim = 1)

    return w_s * r_s + w_m * r_m + w_l * r_l

def _run_compare_worker(kwargs: dict) -> tuple[str, dict]:
    return kwargs['mode'], run_single(**kwargs)

def run_single(
    mode: str = 'horizon_split_3',
    seed: int = 42,
    total_steps: int = 800_000,
    num_envs: int = 64,
    rollout_steps: int = 64,
    epochs: int = 4,
    num_minibatches: int = 8,
    lr: float = 8e-4,
    lr_end: float = 1e-4,
    critic_lr: float = 1.5e-3,
    eps_clip: float = 0.2,
    value_clip_scale: float = 0.5,
    entropy_coef: float = 0.005,
    max_grad_norm: float = 1.0,
    actor_loss_type: str = 'ppo',
    critic_hidden: int | None = None,
    reward_weights: str | tuple[float, ...] = '1,1,1',
    finite_time_gae: bool = False,
    num_threads: int = 1,
    out_dir: str | None = None,
    quiet: bool = False
) -> dict:
    assert mode in MODE_PRESETS, f'unknown mode {mode!r}'
    assert actor_loss_type in ACTOR_LOSS_FNS, f'unknown actor_loss_type {actor_loss_type!r}'

    preset = MODE_PRESETS[mode]
    actor_loss_fn = ACTOR_LOSS_FNS[actor_loss_type]
    num_critics = preset['critics']
    weights = parse_weights(reward_weights)

    # default single critic to 128x128 (18.7k params > 3 x 64x64 = 15.7k params) for parameter-matched fairness

    critic_hidden = default(critic_hidden, 128 if num_critics == 1 else 64)

    set_seed(seed)
    torch.set_num_threads(num_threads)
    device = torch.device('cpu')

    env = VecMicrogrid3H(num_envs = num_envs, seed = seed)
    obs = env.reset(seed = seed)

    actor = Actor(env.obs_dim, env.action_dim, hidden_dims = (64, 64)).to(device)
    critics = ModuleList([
        Critic(env.obs_dim, hidden_dims = (critic_hidden, critic_hidden))
        for _ in range(num_critics)
    ]).to(device)

    opt_actor = torch.optim.Adam(actor.parameters(), lr = lr)
    opt_critic = torch.optim.Adam(critics.parameters(), lr = critic_lr)

    steps_per_update = num_envs * rollout_steps
    num_updates = max(1, total_steps // steps_per_update)
    mb_size = steps_per_update // num_minibatches

    def eval_critics(x: Tensor, group_dim: int = -2) -> Tensor:
        if num_critics == 1:
            return critics[0](x)

        return stack([critic(x) for critic in critics], dim = group_dim)

    t_start = time.time()
    history = []

    for update in range(1, num_updates + 1):
        lr_scale = (lr_end / lr) ** ((update - 1) / max(1, num_updates - 1))

        for pg in opt_actor.param_groups:
            pg['lr'] = lr * lr_scale

        for pg in opt_critic.param_groups:
            pg['lr'] = critic_lr * lr_scale

        # rollout collection

        buf_obs = np.zeros((num_envs, rollout_steps, env.obs_dim), dtype = np.float32)
        buf_next_obs = np.zeros((num_envs, rollout_steps, env.obs_dim), dtype = np.float32)
        buf_act = np.zeros((num_envs, rollout_steps, env.action_dim), dtype = np.float32)
        buf_lp = np.zeros((num_envs, rollout_steps), dtype = np.float32)
        buf_r = np.zeros((num_envs, 3, rollout_steps), dtype = np.float32)
        buf_term = np.zeros((num_envs, rollout_steps), dtype = np.bool_)

        for t in range(rollout_steps):
            buf_obs[:, t] = obs
            act_t, lp_t = actor.act(torch.from_numpy(obs).to(device))
            act_np = act_t.cpu().numpy()

            next_obs, time_limit, info = env.step(act_np)

            buf_next_obs[:, t] = info['true_next_obs']
            buf_act[:, t] = act_np
            buf_lp[:, t] = lp_t.cpu().numpy()
            buf_r[:, 0, t] = info['r_short']
            buf_r[:, 1, t] = info['r_med']
            buf_r[:, 2, t] = info['r_long']
            buf_term[:, t] = time_limit

            obs = next_obs

        obs_t = torch.from_numpy(buf_obs).to(device)
        next_obs_t = torch.from_numpy(buf_next_obs).to(device)
        act_t = torch.from_numpy(buf_act).to(device)
        old_lp_t = torch.from_numpy(buf_lp).to(device)
        r_all_t = torch.from_numpy(buf_r).to(device)
        term_t = torch.from_numpy(buf_term).to(device)

        # batched multi-horizon gae

        with torch.no_grad():
            old_v = eval_critics(obs_t, group_dim = 1)
            next_v = eval_critics(next_obs_t, group_dim = 1)
            rewards = pack_lane_rewards(r_all_t, preset, weights)

            gae = calc_gae(
                rewards,
                old_v,
                next_values = next_v,
                terminated = term_t,
                truncated = torch.zeros_like(term_t),
                gamma = preset['gamma'],
                lam = preset['lam'],
                group_dim = 1,
                finite_time = finite_time_gae,
                use_accelerated = False,
                return_advantages = True
            )

            if num_critics > 1:
                evs = tuple(explained_variance(old_v[:, i], gae.returns[:, i]) for i in range(num_critics))
                v_clip = tuple(float(value_clip_scale * max(1., gae.returns[:, i].std().item())) for i in range(num_critics))
            else:
                evs = (explained_variance(old_v, gae.returns),)
                v_clip = float(value_clip_scale * max(1., gae.returns.std().item()))

        flat_obs = rearrange(obs_t, 'b n d -> (b n) d')
        flat_act = rearrange(act_t, 'b n a -> (b n) a')
        flat_old_lp = rearrange(old_lp_t, 'b n -> (b n)')

        flat_pat = 'b g n -> (b n) g' if num_critics > 1 else 'b n -> (b n)'
        flat_old_v = rearrange(old_v, flat_pat)
        flat_ret = rearrange(gae.returns, flat_pat)
        flat_adv = rearrange(gae.advantages, flat_pat)

        # ppo updates

        for _ in range(epochs):
            perm = torch.randperm(steps_per_update, device = device)

            for start in range(0, steps_per_update, mb_size):
                idx = perm[start:start + mb_size]
                mb_obs = flat_obs[idx]

                dist = actor.dist(mb_obs)
                new_lp = dist.log_prob(flat_act[idx]).sum(dim = -1)
                entropy = dist.entropy().sum(dim = -1).mean()

                if num_critics > 1:
                    policy_loss = grouped_actor_loss(
                        new_lp,
                        flat_old_lp[idx],
                        flat_adv[idx],
                        actor_loss_fn = actor_loss_fn,
                        combine = preset['combine'],
                        group_dim = -1,
                        normalize_advantages = True,
                        eps_clip = eps_clip
                    ).mean()
                else:
                    policy_loss = actor_loss_fn(
                        new_lp,
                        flat_old_lp[idx],
                        flat_adv[idx],
                        eps_clip = eps_clip,
                        normalize_advantages = True
                    ).mean()

                opt_actor.zero_grad(set_to_none = True)
                (policy_loss - entropy_coef * entropy).backward()
                nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
                opt_actor.step()

                pred_v = eval_critics(mb_obs, group_dim = -1)
                v_loss = num_critics * clipped_value_loss_fn(pred_v, flat_old_v[idx], flat_ret[idx], clip = v_clip, group_dim = -1)

                opt_critic.zero_grad(set_to_none = True)
                v_loss.backward()
                for critic in critics:
                    nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                opt_critic.step()

        if update == num_updates // 2 or update == num_updates:
            ev = evaluate_policy(actor, device, num_episodes = 256 if update == num_updates else 128, seed = 50_000)
            ev.update(env_steps = update * steps_per_update, wall_s = round(time.time() - t_start, 1), evs = [round(x, 3) for x in evs])
            history.append(ev)

            if not quiet:
                ev_str = ','.join(f'{x:+.2f}' for x in evs)
                print(
                    f'[{mode:19s}|s{seed}|ch={critic_hidden}|rw={weights}] {ev["env_steps"]/1e6:4.2f}M | TOT={ev["total"]:+6.2f} '
                    f'(S={ev["r_short"]:+5.2f}[|f|={ev["abs_freq"]:.2f}] '
                    f'M={ev["r_med"]:5.2f}[err={ev["med_err"]:.2f}] '
                    f'L={ev["r_long"]:5.2f}[err={ev["long_err"]:.2f}]) ev=({ev_str}) {ev["wall_s"]:4.1f}s',
                    flush = True
                )

    if exists(out_dir):
        out_path = Path(out_dir)
        out_path.mkdir(parents = True, exist_ok = True)
        (out_path / 'eval.json').write_text(json.dumps(dict(mode = mode, seed = seed, critic_hidden = critic_hidden, rw = weights, history = history), indent = 2))

    return history[-1]

def main(
    mode: str = 'compare',
    seed: int = 42,
    total_steps: int = 800_000,
    num_envs: int = 64,
    rollout_steps: int = 64,
    epochs: int = 4,
    num_minibatches: int = 8,
    lr: float = 8e-4,
    lr_end: float = 1e-4,
    critic_lr: float = 1.5e-3,
    eps_clip: float = 0.2,
    value_clip_scale: float = 0.5,
    entropy_coef: float = 0.005,
    max_grad_norm: float = 1.0,
    actor_loss_type: str = 'ppo',
    critic_hidden: int | None = None,
    reward_weights: str | tuple[float, ...] = '1,1,1',
    finite_time_gae: bool = False,
    num_threads: int = 1,
    out_dir: str | None = None
):
    if mode == 'verify':
        verify_oracle()
        return

    common = dict(
        seed = seed,
        total_steps = total_steps,
        num_envs = num_envs,
        rollout_steps = rollout_steps,
        epochs = epochs,
        num_minibatches = num_minibatches,
        lr = lr,
        lr_end = lr_end,
        critic_lr = critic_lr,
        eps_clip = eps_clip,
        value_clip_scale = value_clip_scale,
        entropy_coef = entropy_coef,
        max_grad_norm = max_grad_norm,
        actor_loss_type = actor_loss_type,
        critic_hidden = critic_hidden,
        reward_weights = reward_weights,
        finite_time_gae = finite_time_gae,
        num_threads = num_threads
    )

    if mode != 'compare':
        run_single(mode = mode, out_dir = out_dir, **common)
        return

    t0 = time.time()
    workers = min(len(COMPARE_MODES), max(1, (os.cpu_count() or 2) - 1))
    print(f'Microgrid3H comparison (seed={seed}, steps={total_steps:,}, workers={workers})', flush = True)

    jobs = [
        dict(mode = m, out_dir = str(Path(out_dir) / m) if exists(out_dir) else None, quiet = True, **common)
        for m in COMPARE_MODES
    ]

    with ProcessPoolExecutor(max_workers = workers) as pool:
        results = dict(pool.map(_run_compare_worker, jobs))

    print(f'\n{"Mode":17s} | {"Critics":7s} | {"Gamma":19s} | {"Total":7s} | {"Short (|f|)":13s} | {"Med (err)":12s} | {"Long (err)":12s}')
    print('-' * 102)

    for m in COMPARE_MODES:
        p = MODE_PRESETS[m]
        r = results[m]
        print(
            f'{m:17s} | {p["critics"]:^7d} | {str(p["gamma"]):19s} | {r["total"]:+6.2f}  | '
            f'{r["r_short"]:+5.2f} ({r["abs_freq"]:.2f})  | {r["r_med"]:5.2f} ({r["med_err"]:.2f}) | '
            f'{r["r_long"]:5.2f} ({r["long_err"]:.2f})'
        )

    best_single = max(results[m]['total'] for m in COMPARE_MODES if MODE_PRESETS[m]['critics'] == 1)
    hs_total = results['horizon_split_3']['total']
    print(f'\nhorizon_split_3: {hs_total:+.2f} vs best single-horizon: {best_single:+.2f} (delta {hs_total - best_single:+.2f}) in {time.time() - t0:.1f}s')

if __name__ == '__main__':
    fire.Fire(main)
