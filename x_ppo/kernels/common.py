"""
shared dispatch, input preparation, and autograd glue for fused mps / triton actor loss kernels
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from typing import NamedTuple

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable
from torch_einops_utils import ZScoreStats, pad_right_ndim_to

from x_ppo.values import resolve_grouped_mask

# constants

SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

LOSS_PPO = 0
LOSS_SPO = 1
LOSS_HPO = 2

ACTION_NONE    = 0
ACTION_SUM     = 1
ACTION_PER_DIM = 2

MASK_NONE  = 0
MASK_BOOL  = 1
MASK_FLOAT = 2

# bitmask flags shared between metal and triton kernels

FLAG_HAS_CLAMP      = 1 << 0
FLAG_DUAL_CLIP      = 1 << 1
FLAG_ASYMMETRIC     = 1 << 2
FLAG_DELIGHTFUL     = 1 << 3
FLAG_DELIGHT_USE_LR = 1 << 4
FLAG_NORMALIZE_ADV  = 1 << 5
FLAG_HAS_MIN_VAR    = 1 << 6

BWD_NEED_LP     = 1 << 0
BWD_NEED_OLD_LP = 1 << 1
BWD_NEED_ADV    = 1 << 2

# helpers

def exists(val) -> bool:
    return val is not None

def default(val, d):
    return val if exists(val) else d

def cast_tuple(val, length: int = 1) -> tuple:
    return val if isinstance(val, tuple) else ((val,) * length)

def ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den

def tensors_compatible(device_type: str, tensors: tuple[Tensor | None, ...]) -> bool:
    ref_device = None

    for t in tensors:
        if not torch.is_tensor(t):
            continue
        if t.device.type != device_type or t.numel() == 0:
            return False
        if ref_device is None:
            ref_device = t.device
        elif t.device != ref_device:
            return False
        if t.is_complex() or (t.is_floating_point() and t.dtype not in SUPPORTED_DTYPES):
            return False

    return exists(ref_device)

@lru_cache(maxsize = 8)
def dummy_buf(device: torch.device, dtype: torch.dtype = torch.float32) -> Tensor:
    # allocate outside inference_mode so cached placeholders can never poison autograd ctx

    with torch.inference_mode(False), torch.no_grad():
        return torch.empty(1, device = device, dtype = dtype)

def ensure_fp32_contig(t: Tensor, target_shape: tuple[int, ...]) -> Tensor:
    if tuple(t.shape) != target_shape:
        t = t.expand(target_shape)
    if t.dtype != torch.float32:
        t = t.float()
    return t if t.is_contiguous() else t.contiguous()

def build_flags(
    *,
    has_clamp: bool = False,
    dual_clip: bool = False,
    asymmetric: bool = False,
    delightful: bool = False,
    delight_use_lr: bool = False,
    normalize_adv: bool = False,
    has_min_var: bool = False
) -> int:
    return (
        (FLAG_HAS_CLAMP if has_clamp else 0)
        | (FLAG_DUAL_CLIP if dual_clip else 0)
        | (FLAG_ASYMMETRIC if asymmetric else 0)
        | (FLAG_DELIGHTFUL if delightful else 0)
        | (FLAG_DELIGHT_USE_LR if delight_use_lr else 0)
        | (FLAG_NORMALIZE_ADV if normalize_adv else 0)
        | (FLAG_HAS_MIN_VAR if has_min_var else 0)
    )

def bwd_need_flags(need_lp: bool, need_old_lp: bool, need_adv: bool) -> int:
    return (
        (BWD_NEED_LP if need_lp else 0)
        | (BWD_NEED_OLD_LP if need_old_lp else 0)
        | (BWD_NEED_ADV if need_adv else 0)
    )

def validate_hpo_params(
    eps_clip: float | tuple[float, float],
    target_scale: float | tuple[float, float],
    log_ratio_clamp: tuple[float, float] | None
) -> tuple[float, float, float, float]:
    eps_low, eps_high = cast_tuple(eps_clip, 2)
    scale_low, scale_high = cast_tuple(target_scale, 2)

    if min(scale_low, scale_high) < 1.:
        raise ValueError('target_scale must be >= 1. to preserve exact on-policy gradient')

    if exists(log_ratio_clamp):
        clamp_low, clamp_high = log_ratio_clamp
        min_low = -(scale_low + 1.) * eps_low
        min_high = (scale_high + 1.) * eps_high

        if clamp_low > min_low or clamp_high < min_high:
            raise ValueError(f'log_ratio_clamp too tight for hpo - needs ({min_low}, {min_high})')

    return float(eps_low), float(eps_high), float(scale_low), float(scale_high)

def resolve_mask_tensor(mask: Tensor | None, target_shape: tuple[int, ...]) -> tuple[Tensor | None, int]:
    if not exists(mask):
        return None, MASK_NONE

    if mask.ndim < len(target_shape):
        mask = pad_right_ndim_to(mask, len(target_shape))

    if tuple(mask.shape) != target_shape:
        mask = mask.expand(target_shape)

    if mask.dtype == torch.bool:
        return (mask if mask.is_contiguous() else mask.contiguous()), MASK_BOOL

    if mask.dtype != torch.float32:
        mask = mask.float()

    return (mask if mask.is_contiguous() else mask.contiguous()), MASK_FLOAT

def format_stats(mean_buf: Tensor, var_buf: Tensor, stats_shape: tuple[int, ...]) -> ZScoreStats:
    return ZScoreStats(mean_buf.reshape(stats_shape), var_buf.reshape(stats_shape))

# specs & backend protocol

class LossParams(NamedTuple):
    eps_low: float
    eps_high: float
    dual_thresh: float
    delight_temp: float
    clamp_low: float
    clamp_high: float
    scale_low: float
    scale_high: float
    min_var: float

    @property
    def p0(self) -> tuple[float, float, float, float]:
        return (self.eps_low, self.eps_high, self.dual_thresh, self.delight_temp)

    @property
    def p1(self) -> tuple[float, float, float, float]:
        return (self.clamp_low, self.clamp_high, self.scale_low, self.scale_high)

    @property
    def p2(self) -> tuple[float, float, float, float]:
        return (self.min_var, 0., 0., 0.)

class ActorSpec(NamedTuple):
    step_shape: tuple[int, ...]
    num_steps: int
    action_dim: int
    num_groups: int
    inner_stride: int
    loss_mode: int
    action_mode: int
    mask_mode: int
    flags: int
    params: LossParams

class SeqSpec(NamedTuple):
    batch_shape: tuple[int, ...]
    batch_size: int
    seq_len: int
    action_dim: int
    a_eff: int
    loss_mode: int
    action_mode: int
    mask_mode: int
    adv_is_per_token: bool
    adv_has_action_dim: bool
    flags: int
    need_stats: bool
    params: LossParams

class KernelBackend(NamedTuple):
    welford_stats: Callable
    actor_loss_fwd: Callable
    actor_loss_bwd: Callable
    seq_reduce_fwd: Callable
    seq_scatter_bwd: Callable

# input preparation

def prepare_standard_inputs(
    action_log_probs: Tensor,
    old_action_log_probs: Tensor,
    advantages: Tensor,
    mask: Tensor | None,
    per_action_dim: bool,
    group_dim: int,
    loss_mode: int,
    flags: int,
    need_stats: bool,
    params: LossParams
):
    lp_shape = tuple(action_log_probs.shape)
    old_lp_shape = tuple(old_action_log_probs.shape)
    adv_shape = tuple(advantages.shape)

    if lp_shape == old_lp_shape == adv_shape:
        action_mode = ACTION_NONE
        step_shape = lp_shape
        action_dim = 1
        full_lp_shape = lp_shape
    else:
        if action_log_probs.ndim != old_action_log_probs.ndim:
            return None

        if action_log_probs.ndim == (advantages.ndim + 1):
            action_mode = ACTION_PER_DIM if per_action_dim else ACTION_SUM
            step_shape = tuple(torch.broadcast_shapes(
                action_log_probs.shape[:-1],
                old_action_log_probs.shape[:-1],
                advantages.shape
            ))
            action_dim = torch.broadcast_shapes(
                (action_log_probs.shape[-1],),
                (old_action_log_probs.shape[-1],)
            )[0]
            full_lp_shape = (*step_shape, action_dim)
        else:
            action_mode = ACTION_NONE
            step_shape = tuple(torch.broadcast_shapes(
                action_log_probs.shape,
                old_action_log_probs.shape,
                advantages.shape
            ))
            action_dim = 1
            full_lp_shape = step_shape

        # z_score reduces over unbroadcast advantages; fall back if advantages would expand before stats

        if need_stats and adv_shape != step_shape:
            return None

    num_steps = math.prod(step_shape) if len(step_shape) > 0 else 1
    if num_steps == 0 or action_dim == 0:
        return None

    if exists(mask) and mask.ndim > len(step_shape):
        return None

    lp = ensure_fp32_contig(action_log_probs, full_lp_shape)
    old_lp = ensure_fp32_contig(old_action_log_probs, full_lp_shape)
    adv = ensure_fp32_contig(advantages, step_shape)
    mask_t, mask_mode = resolve_mask_tensor(mask, step_shape)

    if len(step_shape) >= 3:
        g_dim = group_dim % len(step_shape)
        num_groups = step_shape[g_dim]
        inner_stride = math.prod(step_shape[g_dim + 1:]) if (g_dim + 1) < len(step_shape) else 1
        stats_shape = tuple(num_groups if i == g_dim else 1 for i in range(len(step_shape)))
    else:
        num_groups = 1
        inner_stride = 1
        stats_shape = (1,) * len(step_shape)

    spec = ActorSpec(
        step_shape = step_shape,
        num_steps = num_steps,
        action_dim = action_dim,
        num_groups = num_groups,
        inner_stride = inner_stride,
        loss_mode = loss_mode,
        action_mode = action_mode,
        mask_mode = mask_mode,
        flags = flags,
        params = params
    )

    return lp, old_lp, adv, mask_t, spec, stats_shape

def prepare_sequence_inputs(
    action_log_probs: Tensor,
    old_action_log_probs: Tensor,
    advantages: Tensor,
    mask: Tensor | None,
    per_action_dim: bool,
    loss_mode: int,
    flags: int,
    need_stats: bool,
    params: LossParams
):
    if action_log_probs.ndim != old_action_log_probs.ndim:
        return None

    lp_shape = tuple(torch.broadcast_shapes(action_log_probs.shape, old_action_log_probs.shape))
    ndim = len(lp_shape)
    if ndim < 1:
        return None

    has_raw_action_dim = ndim >= 3
    if has_raw_action_dim:
        action_mode = ACTION_PER_DIM if per_action_dim else ACTION_SUM
        batch_shape, seq_len, action_dim = lp_shape[:-2], lp_shape[-2], lp_shape[-1]
    else:
        action_mode = ACTION_NONE
        batch_shape, seq_len, action_dim = lp_shape[:-1], lp_shape[-1], 1

    batch_size = math.prod(batch_shape) if len(batch_shape) > 0 else 1
    if batch_size == 0 or seq_len == 0 or action_dim == 0:
        return None

    # mirror resolve_action_dims + prepare_sequence_advantages shapes

    adv_eff = advantages
    if has_raw_action_dim and per_action_dim and adv_eff.ndim < ndim:
        adv_eff = adv_eff[..., None]

    eff_lp_ndim = ndim if (not has_raw_action_dim or per_action_dim) else (ndim - 1)
    adv_is_per_token = adv_eff.ndim == eff_lp_ndim

    if has_raw_action_dim and per_action_dim:
        if adv_eff.shape[-1] not in (1, action_dim):
            return None
        adv_has_action_dim = (adv_eff.shape[-1] == action_dim) and (action_dim > 1)
        adv_a = action_dim if adv_has_action_dim else 1
        target_adv_shape = (*batch_shape, seq_len, adv_a) if adv_is_per_token else (*batch_shape, adv_a)
        seq_adv_ndim = len(batch_shape) + 1
    else:
        adv_has_action_dim = False
        target_adv_shape = (*batch_shape, seq_len) if adv_is_per_token else batch_shape
        seq_adv_ndim = len(batch_shape)

    if need_stats and tuple(adv_eff.shape) != target_adv_shape:
        return None

    if exists(mask):
        if mask.ndim > len(batch_shape) + 1:
            return None
        mask_t, mask_mode = resolve_mask_tensor(mask, (*batch_shape, seq_len))
        mask_t = mask_t.reshape(batch_size, seq_len)
    else:
        mask_t, mask_mode = None, MASK_NONE

    lp = ensure_fp32_contig(action_log_probs, lp_shape).reshape(batch_size, seq_len, action_dim)
    old_lp = ensure_fp32_contig(old_action_log_probs, lp_shape).reshape(batch_size, seq_len, action_dim)

    adv_exp = ensure_fp32_contig(adv_eff, target_adv_shape)
    adv_a_out = action_dim if adv_has_action_dim else 1
    adv_flat = adv_exp.reshape(batch_size, seq_len, adv_a_out) if adv_is_per_token else adv_exp.reshape(batch_size, adv_a_out)

    spec = SeqSpec(
        batch_shape = batch_shape,
        batch_size = batch_size,
        seq_len = seq_len,
        action_dim = action_dim,
        a_eff = action_dim if action_mode == ACTION_PER_DIM else 1,
        loss_mode = loss_mode,
        action_mode = action_mode,
        mask_mode = mask_mode,
        adv_is_per_token = adv_is_per_token,
        adv_has_action_dim = adv_has_action_dim,
        flags = flags,
        need_stats = need_stats,
        params = params
    )

    return lp, old_lp, adv_flat, mask_t, spec, (1,) * seq_adv_ndim

# autograd functions

class FusedActorLoss(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        lp: Tensor,
        old_lp: Tensor,
        adv: Tensor,
        mask: Tensor | None,
        mean_buf: Tensor,
        var_buf: Tensor,
        max_var_buf: Tensor,
        backend: KernelBackend,
        spec: ActorSpec
    ) -> Tensor:
        out, inv_den = backend.actor_loss_fwd(
            lp, old_lp, adv, mask, mean_buf, var_buf, max_var_buf, spec
        )

        ctx.save_for_backward(lp, old_lp, adv, mask, mean_buf, var_buf, max_var_buf, inv_den)
        ctx.backend = backend
        ctx.spec = spec

        return out if spec.mask_mode != MASK_NONE else out.reshape(spec.step_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        lp, old_lp, adv, mask, mean_buf, var_buf, max_var_buf, inv_den = ctx.saved_tensors
        need_lp, need_old_lp, need_adv = ctx.needs_input_grad[:3]

        grad_lp, grad_old_lp, grad_adv = ctx.backend.actor_loss_bwd(
            grad_out, lp, old_lp, adv, mask,
            mean_buf, var_buf, max_var_buf, inv_den,
            ctx.spec, need_lp, need_old_lp, need_adv
        )

        return grad_lp, grad_old_lp, grad_adv, None, None, None, None, None, None

class FusedSeqActorLoss(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        lp: Tensor,
        old_lp: Tensor,
        adv: Tensor,
        mask: Tensor | None,
        backend: KernelBackend,
        spec: SeqSpec,
        stats_out: list | None
    ) -> Tensor:
        seq_lr, seq_adv, seq_inv_den, seq_mask = backend.seq_reduce_fwd(
            lp, old_lp, adv, mask, spec
        )

        seq_mask_t = seq_mask if spec.mask_mode != MASK_NONE else None
        seq_mask_mode = MASK_BOOL if spec.mask_mode != MASK_NONE else MASK_NONE

        if spec.need_stats:
            stats_mask = seq_mask_t
            if exists(stats_mask) and spec.adv_has_action_dim:
                stats_mask = stats_mask[:, None].expand(spec.batch_size, spec.action_dim).contiguous()

            mean_buf, var_buf, max_var_buf = backend.welford_stats(
                seq_adv, stats_mask, seq_mask_mode, 1, 1,
                need_max_var = bool(spec.flags & FLAG_HAS_MIN_VAR)
            )
        else:
            mean_buf = var_buf = max_var_buf = dummy_buf(lp.device)

        zeros_old = torch.zeros_like(seq_lr)

        if spec.adv_has_action_dim:
            surr_action_mode = ACTION_NONE
            surr_num_steps = spec.batch_size * spec.a_eff
            surr_action_dim = 1
            surr_mask = seq_mask_t[:, None].expand(spec.batch_size, spec.a_eff).contiguous() if exists(seq_mask_t) else None
        else:
            surr_action_mode = ACTION_PER_DIM if spec.action_mode == ACTION_PER_DIM else ACTION_NONE
            surr_num_steps = spec.batch_size
            surr_action_dim = spec.a_eff
            surr_mask = seq_mask_t

        surr_spec = ActorSpec(
            step_shape = spec.batch_shape,
            num_steps = surr_num_steps,
            action_dim = surr_action_dim,
            num_groups = 1,
            inner_stride = 1,
            loss_mode = spec.loss_mode,
            action_mode = surr_action_mode,
            mask_mode = seq_mask_mode,
            flags = spec.flags | FLAG_DELIGHT_USE_LR,
            params = spec.params
        )

        out, inv_den = backend.actor_loss_fwd(
            seq_lr, zeros_old, seq_adv, surr_mask, mean_buf, var_buf, max_var_buf, surr_spec
        )

        if seq_mask_mode == MASK_NONE:
            out = out.reshape(*spec.batch_shape, spec.a_eff).mean(dim = -1) if spec.adv_has_action_dim else out.reshape(spec.batch_shape)

        ctx.save_for_backward(
            seq_lr, zeros_old, seq_adv, seq_inv_den,
            mask, surr_mask, mean_buf, var_buf, max_var_buf, inv_den
        )
        ctx.backend = backend
        ctx.spec = spec
        ctx.surr_spec = surr_spec

        if exists(stats_out):
            stats_out.append((mean_buf, var_buf))

        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        (
            seq_lr, zeros_old, seq_adv, seq_inv_den,
            mask, surr_mask, mean_buf, var_buf, max_var_buf, inv_den
        ) = ctx.saved_tensors

        need_lp, need_old_lp, need_adv = ctx.needs_input_grad[:3]
        if not (need_lp or need_old_lp or need_adv):
            return None, None, None, None, None, None, None

        spec, surr_spec = ctx.spec, ctx.surr_spec

        grad_surr_out = grad_out
        if surr_spec.mask_mode == MASK_NONE and spec.adv_has_action_dim:
            grad_surr_out = (grad_out[..., None] / float(spec.a_eff)).expand(*grad_out.shape, spec.a_eff)

        grad_seq_lr, _, grad_seq_adv = ctx.backend.actor_loss_bwd(
            grad_surr_out, seq_lr, zeros_old, seq_adv, surr_mask,
            mean_buf, var_buf, max_var_buf, inv_den,
            surr_spec, need_lp or need_old_lp, False, need_adv
        )

        grad_lp, grad_old_lp, grad_adv_tok = ctx.backend.seq_scatter_bwd(
            grad_seq_lr, grad_seq_adv, seq_inv_den, mask,
            spec, need_lp, need_old_lp, need_adv and spec.adv_is_per_token
        )

        out_grad_adv = (grad_adv_tok if spec.adv_is_per_token else grad_seq_adv) if need_adv else None
        return grad_lp, grad_old_lp, out_grad_adv, None, None, None, None

# unified entry point & public api factory

def run_fused_actor_loss(
    backend: KernelBackend,
    loss_mode: int,
    action_log_probs: Tensor,
    old_action_log_probs: Tensor,
    advantages: Tensor,
    *,
    eps_clip: float | tuple[float, float] = 0.2,
    mask: Tensor | None = None,
    normalize_advantages: bool = False,
    delightful: bool = False,
    delight_temp: float = 1.,
    dual_clip: bool = False,
    dual_clip_threshold: float = 3.,
    asymmetric: bool = False,
    target_scale: float | tuple[float, float] = 1.25,
    log_ratio_clamp: tuple[float, float] | None = None,
    per_action_dim: bool = False,
    group_dim: int = -2,
    min_advantage_std: float | None = None,
    return_stats: bool = False,
    sequence_wise: bool = False
):
    mask = resolve_grouped_mask(advantages, action_log_probs, mask, group_dim)

    if loss_mode == LOSS_HPO:
        eps_low, eps_high, scale_low, scale_high = validate_hpo_params(eps_clip, target_scale, log_ratio_clamp)
    else:
        eps_low, eps_high = (float(x) for x in cast_tuple(eps_clip, 2))
        scale_low, scale_high = 1.25, 1.25

    has_clamp = exists(log_ratio_clamp)
    clamp_low, clamp_high = (float(log_ratio_clamp[0]), float(log_ratio_clamp[1])) if has_clamp else (0., 0.)
    has_min_var = exists(min_advantage_std)
    min_var = float(min_advantage_std) ** 2 if has_min_var else -1.

    params = LossParams(
        eps_low = eps_low,
        eps_high = eps_high,
        dual_thresh = float(dual_clip_threshold),
        delight_temp = float(delight_temp),
        clamp_low = clamp_low,
        clamp_high = clamp_high,
        scale_low = scale_low,
        scale_high = scale_high,
        min_var = min_var
    )

    # fall back to eager pytorch when differentiating through z_score(advantages)

    if normalize_advantages and advantages.requires_grad:
        return None

    need_stats = normalize_advantages or return_stats or has_min_var
    flags = build_flags(
        has_clamp = has_clamp,
        dual_clip = dual_clip,
        asymmetric = asymmetric,
        delightful = delightful,
        delight_use_lr = sequence_wise,
        normalize_adv = normalize_advantages,
        has_min_var = has_min_var
    )

    with torch.autocast(device_type = action_log_probs.device.type, enabled = False):
        if sequence_wise:
            prepared = prepare_sequence_inputs(
                action_log_probs, old_action_log_probs, advantages,
                mask, per_action_dim, loss_mode, flags, need_stats, params
            )
            if not exists(prepared):
                return None

            lp, old_lp, adv, mask_t, spec, stats_shape = prepared
            stats_out = [] if return_stats else None
            loss = FusedSeqActorLoss.apply(lp, old_lp, adv, mask_t, backend, spec, stats_out)

            if return_stats:
                return loss, format_stats(*stats_out[0], stats_shape)

            return loss

        prepared = prepare_standard_inputs(
            action_log_probs, old_action_log_probs, advantages,
            mask, per_action_dim, group_dim, loss_mode, flags, need_stats, params
        )
        if not exists(prepared):
            return None

        lp, old_lp, adv, mask_t, spec, stats_shape = prepared

        if need_stats:
            mean_buf, var_buf, max_var_buf = backend.welford_stats(
                adv, mask_t, spec.mask_mode, spec.num_groups, spec.inner_stride,
                need_max_var = has_min_var
            )
        else:
            mean_buf = var_buf = max_var_buf = dummy_buf(lp.device)

        loss = FusedActorLoss.apply(lp, old_lp, adv, mask_t, mean_buf, var_buf, max_var_buf, backend, spec)

        if return_stats:
            return loss, format_stats(mean_buf, var_buf, stats_shape)

        return loss

def make_actor_losses(backend: KernelBackend, prefix: str):
    def ppo_actor_loss(
        action_log_probs: Tensor,
        old_action_log_probs: Tensor,
        advantages: Tensor,
        eps_clip: float | tuple[float, float] = 0.2,
        mask: Tensor | None = None,
        normalize_advantages: bool = False,
        delightful: bool = False,
        delight_temp: float = 1.,
        dual_clip: bool = False,
        dual_clip_threshold: float = 3.,
        log_ratio_clamp: tuple[float, float] | None = None,
        per_action_dim: bool = False,
        group_dim: int = -2,
        min_advantage_std: float | None = None,
        return_stats: bool = False,
        sequence_wise: bool = False
    ):
        return run_fused_actor_loss(
            backend, LOSS_PPO,
            action_log_probs, old_action_log_probs, advantages,
            eps_clip = eps_clip,
            mask = mask,
            normalize_advantages = normalize_advantages,
            delightful = delightful,
            delight_temp = delight_temp,
            dual_clip = dual_clip,
            dual_clip_threshold = dual_clip_threshold,
            log_ratio_clamp = log_ratio_clamp,
            per_action_dim = per_action_dim,
            group_dim = group_dim,
            min_advantage_std = min_advantage_std,
            return_stats = return_stats,
            sequence_wise = sequence_wise
        )

    def spo_actor_loss(
        action_log_probs: Tensor,
        old_action_log_probs: Tensor,
        advantages: Tensor,
        eps_clip: float | tuple[float, float] = 0.2,
        mask: Tensor | None = None,
        normalize_advantages: bool = False,
        delightful: bool = False,
        delight_temp: float = 1.,
        asymmetric: bool = False,
        dual_clip: bool = False,
        dual_clip_threshold: float = 3.,
        log_ratio_clamp: tuple[float, float] | None = None,
        per_action_dim: bool = False,
        group_dim: int = -2,
        min_advantage_std: float | None = None,
        return_stats: bool = False,
        sequence_wise: bool = False
    ):
        return run_fused_actor_loss(
            backend, LOSS_SPO,
            action_log_probs, old_action_log_probs, advantages,
            eps_clip = eps_clip,
            mask = mask,
            normalize_advantages = normalize_advantages,
            delightful = delightful,
            delight_temp = delight_temp,
            asymmetric = asymmetric,
            dual_clip = dual_clip,
            dual_clip_threshold = dual_clip_threshold,
            log_ratio_clamp = log_ratio_clamp,
            per_action_dim = per_action_dim,
            group_dim = group_dim,
            min_advantage_std = min_advantage_std,
            return_stats = return_stats,
            sequence_wise = sequence_wise
        )

    def hpo_actor_loss(
        action_log_probs: Tensor,
        old_action_log_probs: Tensor,
        advantages: Tensor,
        eps_clip: float | tuple[float, float] = 0.2,
        target_scale: float | tuple[float, float] = 1.25,
        mask: Tensor | None = None,
        normalize_advantages: bool = False,
        delightful: bool = False,
        delight_temp: float = 1.,
        log_ratio_clamp: tuple[float, float] | None = None,
        per_action_dim: bool = False,
        group_dim: int = -2,
        min_advantage_std: float | None = 1e-6,
        return_stats: bool = False,
        sequence_wise: bool = False
    ):
        return run_fused_actor_loss(
            backend, LOSS_HPO,
            action_log_probs, old_action_log_probs, advantages,
            eps_clip = eps_clip,
            target_scale = target_scale,
            mask = mask,
            normalize_advantages = normalize_advantages,
            delightful = delightful,
            delight_temp = delight_temp,
            log_ratio_clamp = log_ratio_clamp,
            per_action_dim = per_action_dim,
            group_dim = group_dim,
            min_advantage_std = min_advantage_std,
            return_stats = return_stats,
            sequence_wise = sequence_wise
        )

    ppo_actor_loss.__name__ = f'{prefix}_ppo_actor_loss'
    spo_actor_loss.__name__ = f'{prefix}_spo_actor_loss'
    hpo_actor_loss.__name__ = f'{prefix}_hpo_actor_loss'

    return ppo_actor_loss, spo_actor_loss, hpo_actor_loss
