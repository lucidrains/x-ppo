"""
fused cuda / triton kernels for ppo, spo, and hpo actor losses

supports unreduced and masked-mean objectives, multi-critic grouped and global parallel shifted
welford advantage z-scoring, zero-sync min_advantage_std skipping, delightful gating, dual-clip /
decoupled clipping, per-action-dim and summed action log-probs, and sequence-wise (gspo) reductions
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None

    TRITON_AVAILABLE = False

from x_ppo.kernels.common import (
    ACTION_NONE,
    ACTION_PER_DIM,
    ACTION_SUM,
    FLAG_ASYMMETRIC,
    FLAG_DELIGHT_USE_LR,
    FLAG_DELIGHTFUL,
    FLAG_DUAL_CLIP,
    FLAG_HAS_CLAMP,
    FLAG_HAS_MIN_VAR,
    FLAG_NORMALIZE_ADV,
    LOSS_HPO,
    LOSS_PPO,
    LOSS_SPO,
    MASK_BOOL,
    MASK_NONE,
    ActorSpec,
    KernelBackend,
    SeqSpec,
    ceil_div,
    dummy_buf,
    exists,
    make_actor_losses,
    tensors_compatible,
)

# availability & block sizing

def is_triton_kernel_available() -> bool:
    return TRITON_AVAILABLE and torch.cuda.is_available()

def can_use_triton(*tensors: Tensor | None) -> bool:
    return is_triton_kernel_available() and tensors_compatible('cuda', tensors)

def next_pow2(n: int) -> int:
    return 1 << (max(n, 1) - 1).bit_length()

def select_reduce_blocks(n: int, block_n: int = 1024) -> int:
    if n <= 4 * block_n:
        return 1
    return min(256, ceil_div(n, 4 * block_n))

def block_cfg_action(action_mode: int, action_dim: int) -> tuple[int, int]:
    if action_mode == ACTION_NONE:
        return 1024, 1
    block_a = max(2, min(64, next_pow2(action_dim)))
    block_m = max(16, min(256, 1024 // block_a))
    return block_m, block_a

def flag_constexprs(flags: int, num_groups: int) -> dict[str, bool]:
    return dict(
        HAS_CLAMP = bool(flags & FLAG_HAS_CLAMP),
        DUAL_CLIP = bool(flags & FLAG_DUAL_CLIP),
        ASYMMETRIC = bool(flags & FLAG_ASYMMETRIC),
        DELIGHTFUL = bool(flags & FLAG_DELIGHTFUL),
        DELIGHT_USE_LR = bool(flags & FLAG_DELIGHT_USE_LR),
        NORMALIZE_ADV = bool(flags & FLAG_NORMALIZE_ADV),
        HAS_MIN_VAR = bool(flags & FLAG_HAS_MIN_VAR),
        SINGLE_GROUP = (num_groups == 1)
    )

# triton kernels

if TRITON_AVAILABLE:

    _LOSS_PPO = tl.constexpr(LOSS_PPO)
    _LOSS_SPO = tl.constexpr(LOSS_SPO)
    _LOSS_HPO = tl.constexpr(LOSS_HPO)

    _ACTION_NONE    = tl.constexpr(ACTION_NONE)
    _ACTION_SUM     = tl.constexpr(ACTION_SUM)
    _ACTION_PER_DIM = tl.constexpr(ACTION_PER_DIM)

    _MASK_NONE = tl.constexpr(MASK_NONE)
    _MASK_BOOL = tl.constexpr(MASK_BOOL)

    # math, mask & action-dim helpers

    @triton.jit
    def _clamp(x, lo, hi):
        return tl.minimum(tl.maximum(x, lo), hi)

    @triton.jit
    def _sigmoid(x):
        pos = x >= 0.0
        z = tl.exp(tl.where(pos, -x, x))
        return tl.where(pos, 1.0 / (1.0 + z), z / (1.0 + z))

    @triton.jit
    def _should_skip(max_var_ptr, min_var, HAS_MIN_VAR: tl.constexpr):
        if HAS_MIN_VAR:
            return tl.load(max_var_ptr).to(tl.float32) <= min_var
        return False

    @triton.jit
    def _select_delight_lp(lr, lp, DELIGHT_USE_LR: tl.constexpr):
        if DELIGHT_USE_LR:
            return lr
        return lp

    @triton.jit
    def _load_mask_weight(mask_ptr, offs, in_bounds, MASK_MODE: tl.constexpr):
        if MASK_MODE == _MASK_NONE:
            return tl.where(in_bounds, 1.0, 0.0)
        elif MASK_MODE == _MASK_BOOL:
            raw = tl.load(mask_ptr + offs, mask = in_bounds, other = 0)
            return tl.where(in_bounds & (raw != 0), 1.0, 0.0)
        else:
            raw = tl.load(mask_ptr + offs, mask = in_bounds, other = 0.0).to(tl.float32)
            return tl.where(in_bounds, raw, 0.0)

    @triton.jit
    def _welford_merge(c_a, m_a, m2_a, c_b, m_b, m2_b):
        c_tot = c_a + c_b
        safe_c = tl.where(c_tot > 0.0, c_tot, 1.0)
        delta = m_b - m_a
        merged_m = m_a + delta * (c_b / safe_c)
        merged_m2 = m2_a + m2_b + delta * delta * (c_a * c_b / safe_c)
        new_m = tl.where(c_a == 0.0, m_b, tl.where(c_b == 0.0, m_a, merged_m))
        new_m2 = tl.where(c_a == 0.0, m2_b, tl.where(c_b == 0.0, m2_a, merged_m2))
        return c_tot, new_m, new_m2

    @triton.jit
    def _load_norm_adv(
        adv_ptr, mean_ptr, var_ptr,
        step_offs, in_bounds,
        num_groups, inner_stride,
        NORMALIZE_ADV: tl.constexpr, SINGLE_GROUP: tl.constexpr
    ):
        adv = tl.load(adv_ptr + step_offs, mask = in_bounds, other = 0.0).to(tl.float32)
        if NORMALIZE_ADV:
            if SINGLE_GROUP:
                mean = tl.load(mean_ptr).to(tl.float32)
                var = tl.load(var_ptr).to(tl.float32)
            else:
                g = (step_offs // inner_stride) % num_groups
                mean = tl.load(mean_ptr + g, mask = in_bounds, other = 0.0).to(tl.float32)
                var = tl.load(var_ptr + g, mask = in_bounds, other = 0.0).to(tl.float32)
            adv = tl.where(in_bounds, (adv - mean) / tl.sqrt(var + 1e-5), 0.0)
        return adv

    @triton.jit
    def _sum_action_dim(
        lp_ptr, old_lp_ptr, offs_m, active, action_dim,
        BLOCK_M: tl.constexpr, BLOCK_A: tl.constexpr
    ):
        lp_sum = tl.zeros([BLOCK_M], dtype = tl.float32)
        old_sum = tl.zeros([BLOCK_M], dtype = tl.float32)
        for a_start in range(0, action_dim, BLOCK_A):
            offs_a = a_start + tl.arange(0, BLOCK_A).to(tl.int64)
            mask_ma = active[:, None] & (offs_a[None, :] < action_dim)
            ptrs = offs_m[:, None] * action_dim + offs_a[None, :]
            lp_sum += tl.sum(tl.load(lp_ptr + ptrs, mask = mask_ma, other = 0.0).to(tl.float32), axis = 1)
            old_sum += tl.sum(tl.load(old_lp_ptr + ptrs, mask = mask_ma, other = 0.0).to(tl.float32), axis = 1)
        return lp_sum, old_sum

    @triton.jit
    def _dual_clip_bwd(surr, adv, dual_thresh, DUAL_CLIP: tl.constexpr):
        if DUAL_CLIP:
            dual_val = dual_thresh * adv
            is_neg = adv < 0.0
            w_s = tl.where(surr > dual_val, 1.0, tl.where(surr < dual_val, 0.0, 0.5))
            return tl.where(is_neg, -w_s, -1.0), tl.where(is_neg, -(1.0 - w_s) * dual_thresh, 0.0)
        return -1.0, 0.0

    @triton.jit
    def _ppo_clip_bwd(r, adv, lo, hi, d_surr):
        r_clip = _clamp(r, lo, hi)
        surr1 = r * adv
        surr2 = r_clip * adv
        w1 = tl.where(surr1 < surr2, 1.0, tl.where(surr1 > surr2, 0.0, 0.5))
        d_s1 = d_surr * w1
        d_s2 = d_surr * (1.0 - w1)
        d_rc = tl.where((r > lo) & (r < hi), 1.0, 0.0)
        return (d_s1 + d_s2 * d_rc) * adv, d_s1 * r + d_s2 * r_clip

    # unified surrogate evaluation (ppo / spo / hpo)

    @triton.jit
    def _eval_surrogate_fwd(
        lr, adv, delight_lp, active,
        eps_low, eps_high, dual_thresh, delight_temp,
        clamp_low, clamp_high, scale_low, scale_high,
        LOSS_MODE: tl.constexpr,
        HAS_CLAMP: tl.constexpr,
        DUAL_CLIP: tl.constexpr,
        ASYMMETRIC: tl.constexpr,
        DELIGHTFUL: tl.constexpr
    ):
        if DELIGHTFUL:
            z = tl.where(active, (-delight_lp * adv) / delight_temp, 0.0)
            adv = adv * _sigmoid(z)

        if HAS_CLAMP:
            lr_c = _clamp(lr, clamp_low, clamp_high)
        else:
            lr_c = lr
        lr_safe = tl.where(active, lr_c, 0.0)

        if LOSS_MODE == _LOSS_PPO:
            r = tl.exp(lr_safe)
            r_clip = _clamp(r, 1.0 - eps_low, 1.0 + eps_high)
            surr = tl.minimum(r * adv, r_clip * adv)
            if DUAL_CLIP:
                surr = tl.where(adv < 0.0, tl.maximum(surr, dual_thresh * adv), surr)
            out = -surr
        elif LOSS_MODE == _LOSS_SPO:
            r = tl.exp(lr_safe)
            eps = tl.where(r >= 1.0, eps_high, eps_low)
            diff = r - 1.0
            surr = r * adv - (tl.abs(adv) * diff * diff) / (2.0 * eps)
            if DUAL_CLIP:
                surr = tl.where(adv < 0.0, tl.maximum(surr, dual_thresh * adv), surr)
            if ASYMMETRIC:
                r_clip = _clamp(r, 1.0 - eps_low, 1.0 + eps_high)
                ppo_surr = tl.minimum(r * adv, r_clip * adv)
                surr = tl.where(adv > 0.0, ppo_surr, surr)
            out = -surr
        else:
            # LOSS_HPO
            is_pos = adv >= 0.0
            eps = tl.where(is_pos, eps_high, eps_low)
            scale = tl.where(is_pos, scale_high, scale_low)
            sgn = tl.where(is_pos, 1.0, -1.0)
            err = lr_safe - scale * eps * sgn
            aerr = tl.abs(err)
            huber = tl.where(aerr < eps, 0.5 * err * err / eps, aerr - 0.5 * eps)
            out = tl.abs(adv) * huber

        return tl.where(active, out, 0.0)

    @triton.jit
    def _eval_surrogate_bwd(
        lr, adv_in, delight_lp, active,
        eps_low, eps_high, dual_thresh, delight_temp,
        clamp_low, clamp_high, scale_low, scale_high,
        LOSS_MODE: tl.constexpr,
        HAS_CLAMP: tl.constexpr,
        DUAL_CLIP: tl.constexpr,
        ASYMMETRIC: tl.constexpr,
        DELIGHTFUL: tl.constexpr
    ):
        if DELIGHTFUL:
            z = tl.where(active, (-delight_lp * adv_in) / delight_temp, 0.0)
            gate = _sigmoid(z)
            adv = adv_in * gate
        else:
            gate = 1.0
            adv = adv_in

        if HAS_CLAMP:
            lr_c = _clamp(lr, clamp_low, clamp_high)
        else:
            lr_c = lr
        lr_safe = tl.where(active, lr_c, 0.0)

        if LOSS_MODE == _LOSS_PPO or LOSS_MODE == _LOSS_SPO:
            r = tl.exp(lr_safe)
            lo = 1.0 - eps_low
            hi = 1.0 + eps_high

            if LOSS_MODE == _LOSS_PPO:
                surr = tl.minimum(r * adv, _clamp(r, lo, hi) * adv)
                d_surr, d_adv_dual = _dual_clip_bwd(surr, adv, dual_thresh, DUAL_CLIP)
                d_r, d_a = _ppo_clip_bwd(r, adv, lo, hi, d_surr)
                d_a = d_a + d_adv_dual
            else:
                eps = tl.where(r >= 1.0, eps_high, eps_low)
                diff = r - 1.0
                abs_adv = tl.abs(adv)
                surr_spo = r * adv - (abs_adv * diff * diff) / (2.0 * eps)
                d_surr, d_adv_dual = _dual_clip_bwd(surr_spo, adv, dual_thresh, DUAL_CLIP)

                sgn_adv = tl.where(adv > 0.0, 1.0, tl.where(adv < 0.0, -1.0, 0.0))
                d_r = d_surr * (adv - abs_adv * diff / eps)
                d_a = d_surr * (r - sgn_adv * (diff * diff) / (2.0 * eps)) + d_adv_dual

                if ASYMMETRIC:
                    d_r_ppo, d_a_ppo = _ppo_clip_bwd(r, adv, lo, hi, -1.0)
                    use_ppo = adv > 0.0
                    d_r = tl.where(use_ppo, d_r_ppo, d_r)
                    d_a = tl.where(use_ppo, d_a_ppo, d_a)

            d_lr_c = tl.where(d_r == 0.0, 0.0, d_r * r)
            if HAS_CLAMP:
                d_lr = tl.where(active & (lr > clamp_low) & (lr < clamp_high), d_lr_c, 0.0)
            else:
                d_lr = tl.where(active, d_lr_c, 0.0)
            d_adv = tl.where(active, d_a * gate, 0.0)
        else:
            # LOSS_HPO - straight-through log_ratio_clamp (d(lr_c)/d(lr) == 1)
            is_pos = adv >= 0.0
            eps = tl.where(is_pos, eps_high, eps_low)
            scale = tl.where(is_pos, scale_high, scale_low)
            sgn = tl.where(is_pos, 1.0, -1.0)
            err = lr_safe - scale * eps * sgn
            aerr = tl.abs(err)
            huber = tl.where(aerr < eps, 0.5 * err * err / eps, aerr - 0.5 * eps)
            d_huber = tl.where(aerr < eps, err / eps, tl.where(err > 0.0, 1.0, tl.where(err < 0.0, -1.0, 0.0)))
            sgn_adv = tl.where(adv > 0.0, 1.0, tl.where(adv < 0.0, -1.0, 0.0))

            d_lr = tl.where(active, tl.abs(adv) * d_huber, 0.0)
            d_adv = tl.where(active, (sgn_adv * huber) * gate, 0.0)

        return d_lr, d_adv

    # 1. fused parallel shifted-sum + welford stats reduction

    @triton.jit
    def _stats_stage1_kernel(
        adv_ptr, mask_ptr,
        mean_ptr, var_ptr, max_var_ptr,
        part_c_ptr, part_m_ptr, part_m2_ptr,
        group_elems, bpg, num_groups, inner_stride, num_iters,
        MASK_MODE: tl.constexpr,
        SINGLE_GROUP: tl.constexpr,
        SINGLE_BLOCK: tl.constexpr,
        WRITE_MAX_VAR: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        bid = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)

        c = tl.zeros((), dtype = tl.float32)
        m = tl.zeros((), dtype = tl.float32)
        m2 = tl.zeros((), dtype = tl.float32)
        z64 = tl.zeros((), dtype = tl.int64)
        lane = tl.arange(0, BLOCK_N).to(tl.int64)

        for it in range(0, num_iters):
            k = ((z64 + it) * bpg + bid) * BLOCK_N + lane
            in_bounds = k < group_elems
            if SINGLE_GROUP:
                idx = k
            else:
                o = k // inner_stride
                inn = k - o * inner_stride
                idx = (o * num_groups + g) * inner_stride + inn

            w = _load_mask_weight(mask_ptr, idx, in_bounds, MASK_MODE)
            valid = in_bounds & (w != 0.0)
            x = tl.load(adv_ptr + idx, mask = valid, other = 0.0).to(tl.float32)

            tc = tl.sum(valid.to(tl.float32), axis = 0)
            safe_tc = tl.where(tc > 0.0, tc, 1.0)

            # shift by a valid element in the tile to prevent fp32 cancellation on large-mean inputs

            x0 = tl.max(tl.where(valid, x, -3.4e38), axis = 0)
            x0 = tl.where(tc > 0.0, x0, 0.0)
            dx = tl.where(valid, x - x0, 0.0)
            dmean = tl.sum(dx, axis = 0) / safe_tc
            tm = x0 + dmean
            diff = tl.where(valid, dx - dmean, 0.0)
            tm2 = tl.sum(diff * diff, axis = 0)

            c, m, m2 = _welford_merge(c, m, m2, tc, tm, tm2)

        if SINGLE_BLOCK:
            v = tl.where(c > 0.0, m2 / tl.where(c > 0.0, c, 1.0), 0.0)
            tl.store(mean_ptr + g, m)
            tl.store(var_ptr + g, v)
            if WRITE_MAX_VAR:
                tl.store(max_var_ptr, v)
        else:
            out_idx = g * bpg + bid
            tl.store(part_c_ptr + out_idx, c)
            tl.store(part_m_ptr + out_idx, m)
            tl.store(part_m2_ptr + out_idx, m2)

    @triton.jit
    def _stats_stage2_kernel(
        part_c_ptr, part_m_ptr, part_m2_ptr,
        mean_ptr, var_ptr, max_var_ptr,
        bpg,
        WRITE_MAX_VAR: tl.constexpr,
        BLOCK_P: tl.constexpr
    ):
        g = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_P).to(tl.int64)
        in_bounds = offs < bpg
        base = g * bpg + offs

        pc = tl.load(part_c_ptr + base, mask = in_bounds, other = 0.0).to(tl.float32)
        pm = tl.load(part_m_ptr + base, mask = in_bounds, other = 0.0).to(tl.float32)
        pm2 = tl.load(part_m2_ptr + base, mask = in_bounds, other = 0.0).to(tl.float32)

        tot_c = tl.sum(pc, axis = 0)
        safe_c = tl.where(tot_c > 0.0, tot_c, 1.0)
        has_valid = pc > 0.0
        n_valid_blocks = tl.maximum(tl.sum(has_valid.to(tl.float32), axis = 0), 1.0)

        # shift block means by unweighted mean of non-empty blocks to avoid pc*pm cancellation

        m0 = tl.sum(tl.where(has_valid, pm, 0.0), axis = 0) / n_valid_blocks
        mean = tl.where(tot_c > 0.0, m0 + tl.sum(pc * (pm - m0), axis = 0) / safe_c, 0.0)
        diff = pm - mean
        tot_m2 = tl.sum(pm2 + pc * diff * diff, axis = 0)
        var = tl.where(tot_c > 0.0, tot_m2 / safe_c, 0.0)

        tl.store(mean_ptr + g, mean)
        tl.store(var_ptr + g, var)
        if WRITE_MAX_VAR:
            tl.store(max_var_ptr, var)

    # 2a. unreduced actor loss forward (mask == None)

    @triton.jit
    def _actor_loss_unreduced_fwd_kernel(
        lp_ptr, old_lp_ptr, adv_ptr, mean_ptr, var_ptr, max_var_ptr, out_ptr,
        num_steps, action_dim, num_groups, inner_stride,
        eps_low, eps_high, dual_thresh, delight_temp,
        clamp_low, clamp_high, scale_low, scale_high, min_var,
        LOSS_MODE: tl.constexpr,
        ACTION_MODE: tl.constexpr,
        HAS_CLAMP: tl.constexpr,
        DUAL_CLIP: tl.constexpr,
        ASYMMETRIC: tl.constexpr,
        DELIGHTFUL: tl.constexpr,
        DELIGHT_USE_LR: tl.constexpr,
        NORMALIZE_ADV: tl.constexpr,
        HAS_MIN_VAR: tl.constexpr,
        SINGLE_GROUP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_A: tl.constexpr
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < num_steps

        if _should_skip(max_var_ptr, min_var, HAS_MIN_VAR):
            tl.store(out_ptr + offs_m, tl.zeros([BLOCK_M], dtype = tl.float32), mask = mask_m)
        else:
            adv = _load_norm_adv(
                adv_ptr, mean_ptr, var_ptr,
                offs_m, mask_m, num_groups, inner_stride,
                NORMALIZE_ADV, SINGLE_GROUP
            )

            if ACTION_MODE == _ACTION_NONE:
                lp = tl.load(lp_ptr + offs_m, mask = mask_m, other = 0.0).to(tl.float32)
                old_lp = tl.load(old_lp_ptr + offs_m, mask = mask_m, other = 0.0).to(tl.float32)
                lr = lp - old_lp
                dlp = _select_delight_lp(lr, lp, DELIGHT_USE_LR)
                loss = _eval_surrogate_fwd(
                    lr, adv, dlp, mask_m,
                    eps_low, eps_high, dual_thresh, delight_temp,
                    clamp_low, clamp_high, scale_low, scale_high,
                    LOSS_MODE, HAS_CLAMP, DUAL_CLIP, ASYMMETRIC, DELIGHTFUL
                )
                tl.store(out_ptr + offs_m, loss, mask = mask_m)
            elif ACTION_MODE == _ACTION_SUM:
                lp_sum, old_sum = _sum_action_dim(lp_ptr, old_lp_ptr, offs_m, mask_m, action_dim, BLOCK_M, BLOCK_A)
                lr = lp_sum - old_sum
                dlp = _select_delight_lp(lr, lp_sum, DELIGHT_USE_LR)
                loss = _eval_surrogate_fwd(
                    lr, adv, dlp, mask_m,
                    eps_low, eps_high, dual_thresh, delight_temp,
                    clamp_low, clamp_high, scale_low, scale_high,
                    LOSS_MODE, HAS_CLAMP, DUAL_CLIP, ASYMMETRIC, DELIGHTFUL
                )
                tl.store(out_ptr + offs_m, loss, mask = mask_m)
            else:
                acc = tl.zeros([BLOCK_M], dtype = tl.float32)
                for a_start in range(0, action_dim, BLOCK_A):
                    offs_a = a_start + tl.arange(0, BLOCK_A).to(tl.int64)
                    mask_ma = mask_m[:, None] & (offs_a[None, :] < action_dim)
                    ptrs = offs_m[:, None] * action_dim + offs_a[None, :]
                    lp = tl.load(lp_ptr + ptrs, mask = mask_ma, other = 0.0).to(tl.float32)
                    old_lp = tl.load(old_lp_ptr + ptrs, mask = mask_ma, other = 0.0).to(tl.float32)
                    lr = lp - old_lp
                    dlp = _select_delight_lp(lr, lp, DELIGHT_USE_LR)
                    elem = _eval_surrogate_fwd(
                        lr, adv[:, None], dlp, mask_ma,
                        eps_low, eps_high, dual_thresh, delight_temp,
                        clamp_low, clamp_high, scale_low, scale_high,
                        LOSS_MODE, HAS_CLAMP, DUAL_CLIP, ASYMMETRIC, DELIGHTFUL
                    )
                    acc += tl.sum(elem, axis = 1)
                tl.store(out_ptr + offs_m, acc / (action_dim * 1.0), mask = mask_m)

    # 2b. fused masked actor loss forward (mask != None -> scalar loss + inv_den)

    @triton.jit
    def _actor_loss_masked_fwd_kernel(
        lp_ptr, old_lp_ptr, adv_ptr, mask_ptr,
        mean_ptr, var_ptr, max_var_ptr,
        out_ptr, inv_den_ptr, part_num_ptr, part_den_ptr,
        num_steps, action_dim, total_work, num_groups, inner_stride, num_blocks, num_iters,
        eps_low, eps_high, dual_thresh, delight_temp,
        clamp_low, clamp_high, scale_low, scale_high, min_var,
        LOSS_MODE: tl.constexpr,
        ACTION_MODE: tl.constexpr,
        MASK_MODE: tl.constexpr,
        HAS_CLAMP: tl.constexpr,
        DUAL_CLIP: tl.constexpr,
        ASYMMETRIC: tl.constexpr,
        DELIGHTFUL: tl.constexpr,
        DELIGHT_USE_LR: tl.constexpr,
        NORMALIZE_ADV: tl.constexpr,
        HAS_MIN_VAR: tl.constexpr,
        SINGLE_GROUP: tl.constexpr,
        SINGLE_BLOCK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_A: tl.constexpr
    ):
        bid = tl.program_id(0).to(tl.int64)

        if _should_skip(max_var_ptr, min_var, HAS_MIN_VAR):
            zero_f = tl.zeros((), dtype = tl.float32)
            if SINGLE_BLOCK:
                tl.store(out_ptr, zero_f)
                tl.store(inv_den_ptr, zero_f)
            else:
                tl.store(part_num_ptr + bid, zero_f)
                tl.store(part_den_ptr + bid, zero_f)
        else:
            acc_num = tl.zeros((), dtype = tl.float32)
            acc_den = tl.zeros((), dtype = tl.float32)
            z64 = tl.zeros((), dtype = tl.int64)
            lane = tl.arange(0, BLOCK_M).to(tl.int64)

            if ACTION_MODE == _ACTION_PER_DIM:
                inv_a = 1.0 / (action_dim * 1.0)
                for it in range(0, num_iters):
                    idx = ((z64 + it) * num_blocks + bid) * BLOCK_M + lane
                    in_bounds = idx < total_work
                    step_i = idx // action_dim
                    a_idx = idx - step_i * action_dim
                    w = _load_mask_weight(mask_ptr, step_i, in_bounds, MASK_MODE)
                    active = in_bounds & (w != 0.0)
                    acc_den += tl.sum(tl.where(in_bounds & (a_idx == 0), w, 0.0), axis = 0)
                    adv = _load_norm_adv(
                        adv_ptr, mean_ptr, var_ptr,
                        step_i, active, num_groups, inner_stride,
                        NORMALIZE_ADV, SINGLE_GROUP
                    )
                    lp = tl.load(lp_ptr + idx, mask = active, other = 0.0).to(tl.float32)
                    old_lp = tl.load(old_lp_ptr + idx, mask = active, other = 0.0).to(tl.float32)
                    lr = lp - old_lp
                    dlp = _select_delight_lp(lr, lp, DELIGHT_USE_LR)
                    elem = _eval_surrogate_fwd(
                        lr, adv, dlp, active,
                        eps_low, eps_high, dual_thresh, delight_temp,
                        clamp_low, clamp_high, scale_low, scale_high,
                        LOSS_MODE, HAS_CLAMP, DUAL_CLIP, ASYMMETRIC, DELIGHTFUL
                    )
                    acc_num += tl.sum(tl.where(active, (w * inv_a) * elem, 0.0), axis = 0)
            else:
                for it in range(0, num_iters):
                    offs_m = ((z64 + it) * num_blocks + bid) * BLOCK_M + lane
                    mask_m = offs_m < num_steps
                    w = _load_mask_weight(mask_ptr, offs_m, mask_m, MASK_MODE)
                    active = mask_m & (w != 0.0)
                    acc_den += tl.sum(tl.where(mask_m, w, 0.0), axis = 0)
                    adv = _load_norm_adv(
                        adv_ptr, mean_ptr, var_ptr,
                        offs_m, active, num_groups, inner_stride,
                        NORMALIZE_ADV, SINGLE_GROUP
                    )
                    if ACTION_MODE == _ACTION_NONE:
                        lp = tl.load(lp_ptr + offs_m, mask = active, other = 0.0).to(tl.float32)
                        old_lp = tl.load(old_lp_ptr + offs_m, mask = active, other = 0.0).to(tl.float32)
                        lr = lp - old_lp
                        dlp = _select_delight_lp(lr, lp, DELIGHT_USE_LR)
                    else:
                        lp_sum, old_sum = _sum_action_dim(lp_ptr, old_lp_ptr, offs_m, active, action_dim, BLOCK_M, BLOCK_A)
                        lr = lp_sum - old_sum
                        dlp = _select_delight_lp(lr, lp_sum, DELIGHT_USE_LR)

                    elem = _eval_surrogate_fwd(
                        lr, adv, dlp, active,
                        eps_low, eps_high, dual_thresh, delight_temp,
                        clamp_low, clamp_high, scale_low, scale_high,
                        LOSS_MODE, HAS_CLAMP, DUAL_CLIP, ASYMMETRIC, DELIGHTFUL
                    )
                    acc_num += tl.sum(tl.where(active, w * elem, 0.0), axis = 0)

            if SINGLE_BLOCK:
                inv_den = 1.0 / tl.maximum(acc_den, 1e-5)
                tl.store(out_ptr, acc_num * inv_den)
                tl.store(inv_den_ptr, inv_den)
            else:
                tl.store(part_num_ptr + bid, acc_num)
                tl.store(part_den_ptr + bid, acc_den)

    @triton.jit
    def _masked_reduce_finalize_kernel(
        part_num_ptr, part_den_ptr, max_var_ptr, out_ptr, inv_den_ptr,
        num_blocks, min_var,
        HAS_MIN_VAR: tl.constexpr,
        BLOCK_P: tl.constexpr
    ):
        if _should_skip(max_var_ptr, min_var, HAS_MIN_VAR):
            zero_f = tl.zeros((), dtype = tl.float32)
            tl.store(out_ptr, zero_f)
            tl.store(inv_den_ptr, zero_f)
        else:
            offs = tl.arange(0, BLOCK_P).to(tl.int64)
            in_bounds = offs < num_blocks
            tn = tl.sum(tl.load(part_num_ptr + offs, mask = in_bounds, other = 0.0).to(tl.float32), axis = 0)
            td = tl.sum(tl.load(part_den_ptr + offs, mask = in_bounds, other = 0.0).to(tl.float32), axis = 0)
            inv_den = 1.0 / tl.maximum(td, 1e-5)
            tl.store(out_ptr, tn * inv_den)
            tl.store(inv_den_ptr, inv_den)

    # 3. unified actor loss backward

    @triton.jit
    def _actor_loss_bwd_kernel(
        grad_out_ptr, lp_ptr, old_lp_ptr, adv_ptr, mask_ptr,
        mean_ptr, var_ptr, max_var_ptr, inv_den_ptr,
        grad_lp_ptr, grad_old_lp_ptr, grad_adv_ptr,
        num_steps, action_dim, total_elems, num_groups, inner_stride,
        eps_low, eps_high, dual_thresh, delight_temp,
        clamp_low, clamp_high, scale_low, scale_high, min_var,
        LOSS_MODE: tl.constexpr,
        ACTION_MODE: tl.constexpr,
        MASK_MODE: tl.constexpr,
        HAS_CLAMP: tl.constexpr,
        DUAL_CLIP: tl.constexpr,
        ASYMMETRIC: tl.constexpr,
        DELIGHTFUL: tl.constexpr,
        DELIGHT_USE_LR: tl.constexpr,
        NORMALIZE_ADV: tl.constexpr,
        HAS_MIN_VAR: tl.constexpr,
        SINGLE_GROUP: tl.constexpr,
        NEED_LP: tl.constexpr,
        NEED_OLD_LP: tl.constexpr,
        NEED_ADV: tl.constexpr,
        FLAT_PER_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_A: tl.constexpr
    ):
        pid = tl.program_id(0).to(tl.int64)
        skip = _should_skip(max_var_ptr, min_var, HAS_MIN_VAR)

        if FLAT_PER_DIM:
            idx = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            in_bounds = idx < total_elems

            if skip:
                zeros = tl.zeros([BLOCK_M], dtype = tl.float32)
                if NEED_LP:
                    tl.store(grad_lp_ptr + idx, zeros, mask = in_bounds)
                if NEED_OLD_LP:
                    tl.store(grad_old_lp_ptr + idx, zeros, mask = in_bounds)
            else:
                step_i = idx // action_dim
                inv_a = 1.0 / (action_dim * 1.0)
                if MASK_MODE != _MASK_NONE:
                    w = _load_mask_weight(mask_ptr, step_i, in_bounds, MASK_MODE)
                    active = in_bounds & (w != 0.0)
                    g = (tl.load(grad_out_ptr).to(tl.float32) * w * tl.load(inv_den_ptr).to(tl.float32)) * inv_a
                else:
                    active = in_bounds
                    g = tl.load(grad_out_ptr + step_i, mask = in_bounds, other = 0.0).to(tl.float32) * inv_a

                adv = _load_norm_adv(
                    adv_ptr, mean_ptr, var_ptr,
                    step_i, active, num_groups, inner_stride,
                    NORMALIZE_ADV, SINGLE_GROUP
                )
                lp = tl.load(lp_ptr + idx, mask = active, other = 0.0).to(tl.float32)
                old_lp = tl.load(old_lp_ptr + idx, mask = active, other = 0.0).to(tl.float32)
                lr = lp - old_lp
                dlp = _select_delight_lp(lr, lp, DELIGHT_USE_LR)

                d_lr, _ = _eval_surrogate_bwd(
                    lr, adv, dlp, active,
                    eps_low, eps_high, dual_thresh, delight_temp,
                    clamp_low, clamp_high, scale_low, scale_high,
                    LOSS_MODE, HAS_CLAMP, DUAL_CLIP, ASYMMETRIC, DELIGHTFUL
                )
                gl = tl.where(active, g * d_lr, 0.0)
                if NEED_LP:
                    tl.store(grad_lp_ptr + idx, gl, mask = in_bounds)
                if NEED_OLD_LP:
                    tl.store(grad_old_lp_ptr + idx, -gl, mask = in_bounds)
        else:
            offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            mask_m = offs_m < num_steps

            if skip:
                zeros_m = tl.zeros([BLOCK_M], dtype = tl.float32)
                if ACTION_MODE == _ACTION_NONE:
                    if NEED_LP:
                        tl.store(grad_lp_ptr + offs_m, zeros_m, mask = mask_m)
                    if NEED_OLD_LP:
                        tl.store(grad_old_lp_ptr + offs_m, zeros_m, mask = mask_m)
                else:
                    zeros_ma = tl.zeros([BLOCK_M, BLOCK_A], dtype = tl.float32)
                    for a_start in range(0, action_dim, BLOCK_A):
                        offs_a = a_start + tl.arange(0, BLOCK_A).to(tl.int64)
                        store_mask = mask_m[:, None] & (offs_a[None, :] < action_dim)
                        ptrs = offs_m[:, None] * action_dim + offs_a[None, :]
                        if NEED_LP:
                            tl.store(grad_lp_ptr + ptrs, zeros_ma, mask = store_mask)
                        if NEED_OLD_LP:
                            tl.store(grad_old_lp_ptr + ptrs, zeros_ma, mask = store_mask)
                if NEED_ADV:
                    tl.store(grad_adv_ptr + offs_m, zeros_m, mask = mask_m)
            else:
                if MASK_MODE != _MASK_NONE:
                    w = _load_mask_weight(mask_ptr, offs_m, mask_m, MASK_MODE)
                    active = mask_m & (w != 0.0)
                    g = tl.load(grad_out_ptr).to(tl.float32) * w * tl.load(inv_den_ptr).to(tl.float32)
                else:
                    active = mask_m
                    g = tl.load(grad_out_ptr + offs_m, mask = mask_m, other = 0.0).to(tl.float32)

                adv = _load_norm_adv(
                    adv_ptr, mean_ptr, var_ptr,
                    offs_m, active, num_groups, inner_stride,
                    NORMALIZE_ADV, SINGLE_GROUP
                )

                if ACTION_MODE == _ACTION_NONE:
                    lp = tl.load(lp_ptr + offs_m, mask = active, other = 0.0).to(tl.float32)
                    old_lp = tl.load(old_lp_ptr + offs_m, mask = active, other = 0.0).to(tl.float32)
                    lr = lp - old_lp
                    dlp = _select_delight_lp(lr, lp, DELIGHT_USE_LR)
                    d_lr, d_a = _eval_surrogate_bwd(
                        lr, adv, dlp, active,
                        eps_low, eps_high, dual_thresh, delight_temp,
                        clamp_low, clamp_high, scale_low, scale_high,
                        LOSS_MODE, HAS_CLAMP, DUAL_CLIP, ASYMMETRIC, DELIGHTFUL
                    )
                    gl = tl.where(active, g * d_lr, 0.0)
                    if NEED_LP:
                        tl.store(grad_lp_ptr + offs_m, gl, mask = mask_m)
                    if NEED_OLD_LP:
                        tl.store(grad_old_lp_ptr + offs_m, -gl, mask = mask_m)
                    if NEED_ADV:
                        tl.store(grad_adv_ptr + offs_m, tl.where(active, g * d_a, 0.0), mask = mask_m)
                elif ACTION_MODE == _ACTION_SUM:
                    lp_sum, old_sum = _sum_action_dim(lp_ptr, old_lp_ptr, offs_m, active, action_dim, BLOCK_M, BLOCK_A)
                    lr = lp_sum - old_sum
                    dlp = _select_delight_lp(lr, lp_sum, DELIGHT_USE_LR)
                    d_lr, d_a = _eval_surrogate_bwd(
                        lr, adv, dlp, active,
                        eps_low, eps_high, dual_thresh, delight_temp,
                        clamp_low, clamp_high, scale_low, scale_high,
                        LOSS_MODE, HAS_CLAMP, DUAL_CLIP, ASYMMETRIC, DELIGHTFUL
                    )
                    gl = tl.where(active, g * d_lr, 0.0)
                    if NEED_LP or NEED_OLD_LP:
                        for a_start in range(0, action_dim, BLOCK_A):
                            offs_a = a_start + tl.arange(0, BLOCK_A).to(tl.int64)
                            store_mask = mask_m[:, None] & (offs_a[None, :] < action_dim)
                            ptrs = offs_m[:, None] * action_dim + offs_a[None, :]
                            gl_2d = gl[:, None] + tl.zeros([1, BLOCK_A], dtype = tl.float32)
                            if NEED_LP:
                                tl.store(grad_lp_ptr + ptrs, gl_2d, mask = store_mask)
                            if NEED_OLD_LP:
                                tl.store(grad_old_lp_ptr + ptrs, -gl_2d, mask = store_mask)
                    if NEED_ADV:
                        tl.store(grad_adv_ptr + offs_m, tl.where(active, g * d_a, 0.0), mask = mask_m)
                else:
                    g_elem = g / (action_dim * 1.0)
                    ga_acc = tl.zeros([BLOCK_M], dtype = tl.float32)
                    for a_start in range(0, action_dim, BLOCK_A):
                        offs_a = a_start + tl.arange(0, BLOCK_A).to(tl.int64)
                        in_a = offs_a < action_dim
                        store_mask = mask_m[:, None] & in_a[None, :]
                        act_ma = active[:, None] & in_a[None, :]
                        ptrs = offs_m[:, None] * action_dim + offs_a[None, :]
                        lp = tl.load(lp_ptr + ptrs, mask = act_ma, other = 0.0).to(tl.float32)
                        old_lp = tl.load(old_lp_ptr + ptrs, mask = act_ma, other = 0.0).to(tl.float32)
                        lr = lp - old_lp
                        dlp = _select_delight_lp(lr, lp, DELIGHT_USE_LR)
                        d_lr, d_a = _eval_surrogate_bwd(
                            lr, adv[:, None], dlp, act_ma,
                            eps_low, eps_high, dual_thresh, delight_temp,
                            clamp_low, clamp_high, scale_low, scale_high,
                            LOSS_MODE, HAS_CLAMP, DUAL_CLIP, ASYMMETRIC, DELIGHTFUL
                        )
                        gl_2d = tl.where(act_ma, g_elem[:, None] * d_lr, 0.0)
                        if NEED_LP:
                            tl.store(grad_lp_ptr + ptrs, gl_2d, mask = store_mask)
                        if NEED_OLD_LP:
                            tl.store(grad_old_lp_ptr + ptrs, -gl_2d, mask = store_mask)
                        ga_acc += tl.sum(tl.where(act_ma, g_elem[:, None] * d_a, 0.0), axis = 1)
                    if NEED_ADV:
                        tl.store(grad_adv_ptr + offs_m, ga_acc, mask = mask_m)

    # 4. sequence-wise (gspo) reduction & scatter backward

    @triton.jit
    def _seq_reduce_fwd_kernel(
        lp_ptr, old_lp_ptr, adv_ptr, mask_ptr,
        seq_lr_ptr, seq_adv_ptr, seq_inv_den_ptr, seq_mask_ptr,
        seq_len, action_dim, a_eff,
        ACTION_MODE: tl.constexpr,
        MASK_MODE: tl.constexpr,
        ADV_IS_PER_TOKEN: tl.constexpr,
        ADV_HAS_A: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_A: tl.constexpr
    ):
        b = tl.program_id(0).to(tl.int64)
        a_e = tl.program_id(1).to(tl.int64)

        lr_num = tl.zeros((), dtype = tl.float32)
        den = tl.zeros((), dtype = tl.float32)
        adv_num = tl.zeros((), dtype = tl.float32)
        any_v = tl.zeros((), dtype = tl.float32)

        mask_row = b * seq_len
        lp_row = b * seq_len * action_dim

        for t_start in range(0, seq_len, BLOCK_T):
            offs_t = t_start + tl.arange(0, BLOCK_T).to(tl.int64)
            in_t = offs_t < seq_len
            w = _load_mask_weight(mask_ptr, mask_row + offs_t, in_t, MASK_MODE)
            active = in_t & (w != 0.0)

            den += tl.sum(tl.where(active, w, 0.0), axis = 0)
            any_v += tl.sum(active.to(tl.float32), axis = 0)

            if ACTION_MODE == _ACTION_SUM:
                diff = tl.zeros([BLOCK_T], dtype = tl.float32)
                for a_start in range(0, action_dim, BLOCK_A):
                    offs_a = a_start + tl.arange(0, BLOCK_A).to(tl.int64)
                    mask_ta = active[:, None] & (offs_a[None, :] < action_dim)
                    ptrs = lp_row + offs_t[:, None] * action_dim + offs_a[None, :]
                    lp_t = tl.load(lp_ptr + ptrs, mask = mask_ta, other = 0.0).to(tl.float32)
                    old_t = tl.load(old_lp_ptr + ptrs, mask = mask_ta, other = 0.0).to(tl.float32)
                    diff += tl.sum(lp_t - old_t, axis = 1)
            else:
                ptrs = lp_row + offs_t * action_dim + a_e
                lp_t = tl.load(lp_ptr + ptrs, mask = active, other = 0.0).to(tl.float32)
                old_t = tl.load(old_lp_ptr + ptrs, mask = active, other = 0.0).to(tl.float32)
                diff = lp_t - old_t

            lr_num += tl.sum(tl.where(active, w * diff, 0.0), axis = 0)

            if ADV_IS_PER_TOKEN:
                if ADV_HAS_A:
                    adv_ptrs = lp_row + offs_t * action_dim + a_e
                    adv_t = tl.load(adv_ptr + adv_ptrs, mask = active, other = 0.0).to(tl.float32)
                    adv_num += tl.sum(tl.where(active, w * adv_t, 0.0), axis = 0)
                elif a_e == 0:
                    adv_ptrs = mask_row + offs_t
                    adv_t = tl.load(adv_ptr + adv_ptrs, mask = active, other = 0.0).to(tl.float32)
                    adv_num += tl.sum(tl.where(active, w * adv_t, 0.0), axis = 0)

        if MASK_MODE == _MASK_NONE:
            eff_den = seq_len * 1.0
        else:
            eff_den = tl.maximum(den, 1e-5)
        inv_den = 1.0 / eff_den
        tl.store(seq_lr_ptr + b * a_eff + a_e, lr_num * inv_den)
        if a_e == 0:
            tl.store(seq_inv_den_ptr + b, inv_den)
            if MASK_MODE != _MASK_NONE:
                tl.store(seq_mask_ptr + b, any_v > 0.5)
        if ADV_IS_PER_TOKEN:
            if ADV_HAS_A:
                tl.store(seq_adv_ptr + b * action_dim + a_e, adv_num * inv_den)
            elif a_e == 0:
                tl.store(seq_adv_ptr + b, adv_num * inv_den)

    @triton.jit
    def _seq_scatter_bwd_kernel(
        grad_seq_lr_ptr, grad_seq_adv_ptr, seq_inv_den_ptr, mask_ptr,
        grad_lp_ptr, grad_old_lp_ptr, grad_adv_ptr,
        total_elems, seq_len, action_dim, a_eff,
        MASK_MODE: tl.constexpr,
        NEED_LP: tl.constexpr,
        NEED_OLD_LP: tl.constexpr,
        NEED_ADV: tl.constexpr,
        ADV_IS_PER_TOKEN: tl.constexpr,
        ADV_HAS_A: tl.constexpr,
        HAS_PER_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        idx = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        in_bounds = idx < total_elems

        a = idx % action_dim
        bt = idx // action_dim
        b = bt // seq_len

        w = _load_mask_weight(mask_ptr, bt, in_bounds, MASK_MODE)
        active = in_bounds & (w != 0.0)
        inv_den = tl.load(seq_inv_den_ptr + b, mask = active, other = 0.0).to(tl.float32)
        scale = tl.where(active, w * inv_den, 0.0)

        if HAS_PER_DIM:
            lr_offs = b * a_eff + a
        else:
            lr_offs = b
        g_seq = tl.load(grad_seq_lr_ptr + lr_offs, mask = active, other = 0.0).to(tl.float32)
        gl = g_seq * scale

        if NEED_LP:
            tl.store(grad_lp_ptr + idx, gl, mask = in_bounds)
        if NEED_OLD_LP:
            tl.store(grad_old_lp_ptr + idx, -gl, mask = in_bounds)

        if NEED_ADV and ADV_IS_PER_TOKEN:
            if ADV_HAS_A:
                ga = tl.load(grad_seq_adv_ptr + b * action_dim + a, mask = active, other = 0.0).to(tl.float32) * scale
                tl.store(grad_adv_ptr + idx, ga, mask = in_bounds)
            else:
                write_adv = in_bounds & (a == 0)
                ga = tl.load(grad_seq_adv_ptr + b, mask = write_adv & (w != 0.0), other = 0.0).to(tl.float32) * scale
                tl.store(grad_adv_ptr + bt, ga, mask = write_adv)

# triton backend primitives

def _triton_welford_stats(
    adv: Tensor,
    mask: Tensor | None,
    mask_mode: int,
    num_groups: int,
    inner_stride: int,
    need_max_var: bool
) -> tuple[Tensor, Tensor, Tensor]:
    dev = adv.device
    group_elems = adv.numel() // num_groups
    block_n = 1024
    bpg = select_reduce_blocks(group_elems, block_n)
    num_iters = ceil_div(group_elems, bpg * block_n)

    mean_buf = torch.empty(num_groups, device = dev, dtype = torch.float32)
    var_buf = torch.empty(num_groups, device = dev, dtype = torch.float32)
    write_single_max = need_max_var and (num_groups == 1)
    max_var_buf = torch.empty(1, device = dev, dtype = torch.float32) if write_single_max else dummy_buf(dev)

    if bpg == 1:
        part_c = part_m = part_m2 = dummy_buf(dev)
    else:
        part_c = torch.empty(num_groups * bpg, device = dev, dtype = torch.float32)
        part_m = torch.empty(num_groups * bpg, device = dev, dtype = torch.float32)
        part_m2 = torch.empty(num_groups * bpg, device = dev, dtype = torch.float32)

    mask_arg = mask if exists(mask) else dummy_buf(dev, torch.bool)

    _stats_stage1_kernel[(bpg, num_groups)](
        adv, mask_arg,
        mean_buf, var_buf, max_var_buf,
        part_c, part_m, part_m2,
        group_elems, bpg, num_groups, inner_stride, num_iters,
        MASK_MODE = mask_mode,
        SINGLE_GROUP = (num_groups == 1),
        SINGLE_BLOCK = (bpg == 1),
        WRITE_MAX_VAR = write_single_max,
        BLOCK_N = block_n
    )

    if bpg > 1:
        _stats_stage2_kernel[(num_groups,)](
            part_c, part_m, part_m2,
            mean_buf, var_buf, max_var_buf,
            bpg,
            WRITE_MAX_VAR = write_single_max,
            BLOCK_P = max(16, next_pow2(bpg))
        )

    if need_max_var and num_groups > 1:
        max_var_buf = var_buf.amax().reshape(1)

    return mean_buf, var_buf, max_var_buf

def _triton_actor_loss_fwd(
    lp: Tensor,
    old_lp: Tensor,
    adv: Tensor,
    mask: Tensor | None,
    mean_buf: Tensor,
    var_buf: Tensor,
    max_var_buf: Tensor,
    spec: ActorSpec
) -> tuple[Tensor, Tensor]:
    dev = lp.device
    flag_kw = flag_constexprs(spec.flags, spec.num_groups)

    if spec.mask_mode == MASK_NONE:
        out = torch.empty(spec.num_steps, device = dev, dtype = torch.float32)
        block_m, block_a = block_cfg_action(spec.action_mode, spec.action_dim)
        _actor_loss_unreduced_fwd_kernel[(ceil_div(spec.num_steps, block_m),)](
            lp, old_lp, adv, mean_buf, var_buf, max_var_buf, out,
            spec.num_steps, spec.action_dim, spec.num_groups, spec.inner_stride,
            *spec.params,
            LOSS_MODE = spec.loss_mode,
            ACTION_MODE = spec.action_mode,
            BLOCK_M = block_m,
            BLOCK_A = block_a,
            **flag_kw
        )
        return out, dummy_buf(dev)

    if spec.action_mode == ACTION_PER_DIM:
        block_m, block_a = 1024, 1
        total_work = spec.num_steps * spec.action_dim
    else:
        block_m, block_a = block_cfg_action(spec.action_mode, spec.action_dim)
        total_work = spec.num_steps

    num_blocks = select_reduce_blocks(total_work, block_m)
    num_iters = ceil_div(total_work, num_blocks * block_m)
    out = torch.empty(1, device = dev, dtype = torch.float32)
    inv_den = torch.empty(1, device = dev, dtype = torch.float32)

    if num_blocks == 1:
        part_num = part_den = dummy_buf(dev)
    else:
        part_num = torch.empty(num_blocks, device = dev, dtype = torch.float32)
        part_den = torch.empty(num_blocks, device = dev, dtype = torch.float32)

    mask_arg = mask if exists(mask) else dummy_buf(dev, torch.bool)

    _actor_loss_masked_fwd_kernel[(num_blocks,)](
        lp, old_lp, adv, mask_arg,
        mean_buf, var_buf, max_var_buf,
        out, inv_den, part_num, part_den,
        spec.num_steps, spec.action_dim, total_work, spec.num_groups, spec.inner_stride, num_blocks, num_iters,
        *spec.params,
        LOSS_MODE = spec.loss_mode,
        ACTION_MODE = spec.action_mode,
        MASK_MODE = spec.mask_mode,
        SINGLE_BLOCK = (num_blocks == 1),
        BLOCK_M = block_m,
        BLOCK_A = block_a,
        **flag_kw
    )

    if num_blocks > 1:
        _masked_reduce_finalize_kernel[(1,)](
            part_num, part_den, max_var_buf, out, inv_den,
            num_blocks, spec.params.min_var,
            HAS_MIN_VAR = flag_kw['HAS_MIN_VAR'],
            BLOCK_P = max(16, next_pow2(num_blocks))
        )

    return out.squeeze(0), inv_den

def _triton_actor_loss_bwd(
    grad_out: Tensor,
    lp: Tensor,
    old_lp: Tensor,
    adv: Tensor,
    mask: Tensor | None,
    mean_buf: Tensor,
    var_buf: Tensor,
    max_var_buf: Tensor,
    inv_den: Tensor,
    spec: ActorSpec,
    need_lp: bool,
    need_old_lp: bool,
    need_adv: bool
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    if not (need_lp or need_old_lp or need_adv):
        return None, None, None

    dev = lp.device
    grad_out_c = grad_out.float().contiguous().reshape(-1)
    grad_lp = torch.empty_like(lp) if need_lp else dummy_buf(dev)
    grad_old_lp = torch.empty_like(old_lp) if need_old_lp else dummy_buf(dev)
    grad_adv = torch.empty_like(adv) if need_adv else dummy_buf(dev)
    mask_arg = mask if exists(mask) else dummy_buf(dev, torch.bool)

    total_elems = spec.num_steps * spec.action_dim
    flat_per_dim = (spec.action_mode == ACTION_PER_DIM) and (not need_adv)
    if flat_per_dim:
        block_m, block_a = 1024, 1
        grid_n = ceil_div(total_elems, block_m)
    else:
        block_m, block_a = block_cfg_action(spec.action_mode, spec.action_dim)
        grid_n = ceil_div(spec.num_steps, block_m)

    _actor_loss_bwd_kernel[(grid_n,)](
        grad_out_c, lp, old_lp, adv, mask_arg,
        mean_buf, var_buf, max_var_buf, inv_den,
        grad_lp, grad_old_lp, grad_adv,
        spec.num_steps, spec.action_dim, total_elems, spec.num_groups, spec.inner_stride,
        *spec.params,
        LOSS_MODE = spec.loss_mode,
        ACTION_MODE = spec.action_mode,
        MASK_MODE = spec.mask_mode,
        NEED_LP = need_lp,
        NEED_OLD_LP = need_old_lp,
        NEED_ADV = need_adv,
        FLAT_PER_DIM = flat_per_dim,
        BLOCK_M = block_m,
        BLOCK_A = block_a,
        **flag_constexprs(spec.flags, spec.num_groups)
    )

    return (
        grad_lp if need_lp else None,
        grad_old_lp if need_old_lp else None,
        grad_adv if need_adv else None
    )

def _triton_seq_reduce_fwd(
    lp: Tensor,
    old_lp: Tensor,
    adv: Tensor,
    mask: Tensor | None,
    spec: SeqSpec
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    dev = lp.device
    seq_lr = torch.empty((spec.batch_size, spec.a_eff), device = dev, dtype = torch.float32)
    seq_inv_den = torch.empty(spec.batch_size, device = dev, dtype = torch.float32)
    seq_mask = torch.empty(spec.batch_size, device = dev, dtype = torch.bool) if spec.mask_mode != MASK_NONE else dummy_buf(dev, torch.bool)
    seq_adv = torch.empty((spec.batch_size, spec.action_dim if spec.adv_has_action_dim else 1), device = dev, dtype = torch.float32) if spec.adv_is_per_token else adv

    mask_arg = mask if exists(mask) else dummy_buf(dev, torch.bool)
    if spec.action_mode == ACTION_SUM:
        block_a = max(2, min(64, next_pow2(spec.action_dim)))
        block_t = max(16, min(256, 1024 // block_a))
    else:
        block_a = 1
        block_t = min(1024, max(32, next_pow2(spec.seq_len)))

    _seq_reduce_fwd_kernel[(spec.batch_size, spec.a_eff)](
        lp, old_lp, adv, mask_arg,
        seq_lr, seq_adv, seq_inv_den, seq_mask,
        spec.seq_len, spec.action_dim, spec.a_eff,
        ACTION_MODE = spec.action_mode,
        MASK_MODE = spec.mask_mode,
        ADV_IS_PER_TOKEN = spec.adv_is_per_token,
        ADV_HAS_A = spec.adv_has_action_dim,
        BLOCK_T = block_t,
        BLOCK_A = block_a
    )
    return seq_lr, seq_adv, seq_inv_den, seq_mask

def _triton_seq_scatter_bwd(
    grad_seq_lr: Tensor | None,
    grad_seq_adv: Tensor | None,
    seq_inv_den: Tensor,
    mask: Tensor | None,
    spec: SeqSpec,
    need_lp: bool,
    need_old_lp: bool,
    need_adv_tok: bool
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    if not (need_lp or need_old_lp or need_adv_tok):
        return None, None, None

    dev = seq_inv_den.device
    total_elems = spec.batch_size * spec.seq_len * spec.action_dim
    grad_lp = torch.empty((spec.batch_size, spec.seq_len, spec.action_dim), device = dev, dtype = torch.float32) if need_lp else dummy_buf(dev)
    grad_old_lp = torch.empty((spec.batch_size, spec.seq_len, spec.action_dim), device = dev, dtype = torch.float32) if need_old_lp else dummy_buf(dev)
    grad_adv = torch.empty((spec.batch_size, spec.seq_len, spec.action_dim if spec.adv_has_action_dim else 1), device = dev, dtype = torch.float32) if need_adv_tok else dummy_buf(dev)

    mask_arg = mask if exists(mask) else dummy_buf(dev, torch.bool)
    block_n = 1024

    _seq_scatter_bwd_kernel[(ceil_div(total_elems, block_n),)](
        grad_seq_lr if exists(grad_seq_lr) else dummy_buf(dev),
        grad_seq_adv if exists(grad_seq_adv) else dummy_buf(dev),
        seq_inv_den, mask_arg,
        grad_lp, grad_old_lp, grad_adv,
        total_elems, spec.seq_len, spec.action_dim, spec.a_eff,
        MASK_MODE = spec.mask_mode,
        NEED_LP = need_lp,
        NEED_OLD_LP = need_old_lp,
        NEED_ADV = need_adv_tok,
        ADV_IS_PER_TOKEN = spec.adv_is_per_token,
        ADV_HAS_A = spec.adv_has_action_dim,
        HAS_PER_DIM = spec.a_eff > 1,
        BLOCK_N = block_n
    )
    return (
        grad_lp if need_lp else None,
        grad_old_lp if need_old_lp else None,
        grad_adv if need_adv_tok else None
    )

TRITON_BACKEND = KernelBackend(
    welford_stats = _triton_welford_stats,
    actor_loss_fwd = _triton_actor_loss_fwd,
    actor_loss_bwd = _triton_actor_loss_bwd,
    seq_reduce_fwd = _triton_seq_reduce_fwd,
    seq_scatter_bwd = _triton_seq_scatter_bwd
)

# public api & backend dispatch aliases

triton_ppo_actor_loss, triton_spo_actor_loss, triton_hpo_actor_loss = make_actor_losses(TRITON_BACKEND, 'triton')

can_use        = can_use_triton
ppo_actor_loss = triton_ppo_actor_loss
spo_actor_loss = triton_spo_actor_loss
hpo_actor_loss = triton_hpo_actor_loss
