"""
fused metal / mps kernels for ppo, spo, and hpo actor losses

supports unreduced and masked-mean objectives, multi-critic grouped and global parallel welford
advantage z-scoring, zero-sync min_advantage_std skipping, delightful gating, dual-clip / decoupled
clipping, per-action-dim and summed action log-probs, and sequence-wise (gspo) reductions
"""

from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor

from x_ppo.kernels.common import (
    ACTION_PER_DIM,
    MASK_BOOL,
    MASK_FLOAT,
    MASK_NONE,
    ActorSpec,
    KernelBackend,
    SeqSpec,
    bwd_need_flags,
    ceil_div,
    dummy_buf,
    exists,
    make_actor_losses,
    tensors_compatible,
)

# availability & grid selection

def is_mps_kernel_available() -> bool:
    return (
        hasattr(torch.backends, 'mps')
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, 'compile_shader')
    )

def can_use_mps(*tensors: Tensor | None) -> bool:
    return is_mps_kernel_available() and tensors_compatible('mps', tensors)

def select_tg_size(n: int) -> int:
    if n <= 32:
        return 32
    if n <= 64:
        return 64
    if n <= 128:
        return 128
    return 256

def select_reduce_grid(n: int) -> tuple[int, int]:
    if n <= 128:
        return 1, 32
    if n <= 1024:
        return 1, 256
    return min(256, ceil_div(n, 512)), 256

def mask_bufs(mask: Tensor | None, mask_mode: int, dev: torch.device) -> tuple[Tensor, Tensor]:
    if mask_mode == MASK_BOOL:
        return mask, dummy_buf(dev, torch.float32)
    if mask_mode == MASK_FLOAT:
        return dummy_buf(dev, torch.bool), mask
    return dummy_buf(dev, torch.bool), dummy_buf(dev, torch.float32)

# metal shaders

METAL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

#define LOSS_PPO 0u
#define LOSS_SPO 1u
#define LOSS_HPO 2u

#define ACTION_NONE    0u
#define ACTION_SUM     1u
#define ACTION_PER_DIM 2u

#define MASK_NONE  0u
#define MASK_BOOL  1u
#define MASK_FLOAT 2u

#define FLAG_HAS_CLAMP      (1u << 0u)
#define FLAG_DUAL_CLIP      (1u << 1u)
#define FLAG_ASYMMETRIC     (1u << 2u)
#define FLAG_DELIGHTFUL     (1u << 3u)
#define FLAG_DELIGHT_USE_LR (1u << 4u)
#define FLAG_NORMALIZE_ADV  (1u << 5u)
#define FLAG_HAS_MIN_VAR    (1u << 6u)

#define BWD_NEED_LP     (1u << 0u)
#define BWD_NEED_OLD_LP (1u << 1u)
#define BWD_NEED_ADV    (1u << 2u)

#define Z_SCORE_EPS     1e-5f
#define MASKED_MEAN_EPS 1e-5f

// math & memory helpers

inline float sigmoid_f(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + exp(-x));
    }
    float ex = exp(x);
    return ex / (1.0f + ex);
}

inline float load_mask_weight(
    ulong idx,
    uint mask_mode,
    device const uchar* mask_bool,
    device const float* mask_f32
) {
    if (mask_mode == MASK_BOOL)  return mask_bool[idx] ? 1.0f : 0.0f;
    if (mask_mode == MASK_FLOAT) return mask_f32[idx];
    return 1.0f;
}

inline bool load_mask_valid(
    ulong idx,
    uint mask_mode,
    device const uchar* mask_bool,
    device const float* mask_f32
) {
    if (mask_mode == MASK_BOOL)  return mask_bool[idx] != 0u;
    if (mask_mode == MASK_FLOAT) return mask_f32[idx] != 0.0f;
    return true;
}

inline float normalize_adv_f(
    float a,
    ulong step_idx,
    uint flags,
    ulong num_groups,
    ulong inner,
    device const float* mean_buf,
    device const float* var_buf
) {
    if (flags & FLAG_NORMALIZE_ADV) {
        ulong g = (num_groups == 1u) ? 0u : ((step_idx / inner) % num_groups);
        a = (a - mean_buf[g]) * rsqrt(var_buf[g] + Z_SCORE_EPS);
    }
    return a;
}

inline void sum_action_dim(
    device const float* lp_buf,
    device const float* old_lp_buf,
    ulong base,
    ulong action_dim,
    thread float& lp_sum,
    thread float& old_sum
) {
    lp_sum = 0.0f;
    old_sum = 0.0f;
    for (ulong a = 0u; a < action_dim; ++a) {
        lp_sum  += lp_buf[base + a];
        old_sum += old_lp_buf[base + a];
    }
}

inline void write_masked_result(
    bool skip,
    float num,
    float den,
    device float* out_buf,
    device float* inv_den_buf
) {
    if (skip) {
        out_buf[0]     = 0.0f;
        inv_den_buf[0] = 0.0f;
    } else {
        float inv_den  = 1.0f / max(den, MASKED_MEAN_EPS);
        out_buf[0]     = num * inv_den;
        inv_den_buf[0] = inv_den;
    }
}

// chan parallel welford & threadgroup reductions

inline void welford_merge(
    thread float& c_a, thread float& m_a, thread float& m2_a,
    float c_b, float m_b, float m2_b
) {
    if (c_b == 0.0f) return;
    if (c_a == 0.0f) {
        c_a = c_b; m_a = m_b; m2_a = m2_b;
        return;
    }
    float c = c_a + c_b;
    float delta = m_b - m_a;
    m_a  = m_a + delta * (c_b / c);
    m2_a = m2_a + m2_b + delta * delta * (c_a * c_b / c);
    c_a  = c;
}

inline void tg_welford_reduce(
    thread float& c, thread float& m, thread float& m2,
    threadgroup float* sc, threadgroup float* sm, threadgroup float* sm2,
    uint tg_size, uint sg, uint lane
) {
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float oc  = simd_shuffle_down(c,  off);
        float om  = simd_shuffle_down(m,  off);
        float om2 = simd_shuffle_down(m2, off);
        welford_merge(c, m, m2, oc, om, om2);
    }
    if (tg_size <= 32u) return;

    uint num_sgs = (tg_size + 31u) >> 5u;
    if (lane == 0u) {
        sc[sg]  = c;
        sm[sg]  = m;
        sm2[sg] = m2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        c  = (lane < num_sgs) ? sc[lane]  : 0.0f;
        m  = (lane < num_sgs) ? sm[lane]  : 0.0f;
        m2 = (lane < num_sgs) ? sm2[lane] : 0.0f;
        for (ushort off = 4u; off > 0u; off >>= 1u) {
            float oc  = simd_shuffle_down(c,  off);
            float om  = simd_shuffle_down(m,  off);
            float om2 = simd_shuffle_down(m2, off);
            welford_merge(c, m, m2, oc, om, om2);
        }
    }
}

template <uint K>
inline void tg_sum_n(thread float (&v)[K], threadgroup float (&s)[K][8], uint tg_size, uint sg, uint lane) {
    for (uint i = 0u; i < K; ++i) v[i] = simd_sum(v[i]);
    if (tg_size <= 32u) return;

    uint num_sgs = (tg_size + 31u) >> 5u;
    if (lane == 0u) {
        for (uint i = 0u; i < K; ++i) s[i][sg] = v[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        for (uint i = 0u; i < K; ++i) {
            float t = simd_sum(lane < num_sgs ? s[i][lane] : 0.0f);
            if (lane == 0u) s[i][0] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < K; ++i) v[i] = s[i][0];
}

// 1. fused parallel shifted-sum + welford stats reduction

kernel void stats_stage1(
    device const float* adv_buf      [[buffer(0)]],
    device const uchar* mask_bool    [[buffer(1)]],
    device const float* mask_f32     [[buffer(2)]],
    device float*       mean_buf     [[buffer(3)]],
    device float*       var_buf      [[buffer(4)]],
    device float*       max_var_buf  [[buffer(5)]],
    device float*       part_c       [[buffer(6)]],
    device float*       part_m       [[buffer(7)]],
    device float*       part_m2      [[buffer(8)]],
    constant ulong4&    dims         [[buffer(9)]],   // (group_elems, blocks_per_group, num_groups, inner_stride)
    constant ulong4&    extra        [[buffer(10)]],  // (mask_mode, write_max_var, 0, 0)
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint2 tg_size_2                  [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint tg_size       = tg_size_2.x;
    ulong group_elems  = dims.x;
    ulong bpg          = dims.y;
    ulong num_groups   = dims.z;
    ulong inner        = dims.w;
    uint mask_mode     = (uint)extra.x;
    bool write_max_var = (extra.y != 0u);

    ulong bid = (ulong)tgid.x;
    ulong g   = (ulong)tgid.y;
    if (bid >= bpg || g >= num_groups) return;

    float c = 0.0f, x0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    ulong stride = bpg * (ulong)tg_size;

    for (ulong k = bid * (ulong)tg_size + (ulong)tid; k < group_elems; k += stride) {
        ulong idx;
        if (num_groups == 1u) {
            idx = k;
        } else {
            ulong o = k / inner;
            ulong inn = k - o * inner;
            idx = (o * num_groups + g) * inner + inn;
        }
        if (load_mask_valid(idx, mask_mode, mask_bool, mask_f32)) {
            float x = adv_buf[idx];
            if (c == 0.0f) {
                x0 = x;
            } else {
                float dx = x - x0;
                s1 += dx;
                s2 = fma(dx, dx, s2);
            }
            c += 1.0f;
        }
    }

    float m = 0.0f, m2 = 0.0f;
    if (c > 0.0f) {
        float dmean = s1 / c;
        m  = x0 + dmean;
        m2 = max(0.0f, s2 - s1 * dmean);
    }

    threadgroup float sc[8], sm[8], sm2[8];
    tg_welford_reduce(c, m, m2, sc, sm, sm2, tg_size, sg, lane);

    if (tid == 0u) {
        if (bpg == 1u) {
            float v = (c > 0.0f) ? (m2 / c) : 0.0f;
            mean_buf[g] = m;
            var_buf[g]  = v;
            if (write_max_var) max_var_buf[0] = v;
        } else {
            ulong out_idx = g * bpg + bid;
            part_c[out_idx]  = c;
            part_m[out_idx]  = m;
            part_m2[out_idx] = m2;
        }
    }
}

kernel void stats_stage2(
    device const float* part_c       [[buffer(0)]],
    device const float* part_m       [[buffer(1)]],
    device const float* part_m2      [[buffer(2)]],
    device float*       mean_buf     [[buffer(3)]],
    device float*       var_buf      [[buffer(4)]],
    device float*       max_var_buf  [[buffer(5)]],
    constant ulong4&    dims         [[buffer(6)]],   // (blocks_per_group, num_groups, write_max_var, 0)
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    ulong bpg          = dims.x;
    ulong num_groups   = dims.y;
    bool write_max_var = (dims.z != 0u);
    ulong g            = (ulong)tgid;
    if (g >= num_groups) return;

    float c = 0.0f, m = 0.0f, m2 = 0.0f;
    ulong base = g * bpg;
    for (ulong k = (ulong)tid; k < bpg; k += (ulong)tg_size) {
        welford_merge(c, m, m2, part_c[base + k], part_m[base + k], part_m2[base + k]);
    }

    threadgroup float sc[8], sm[8], sm2[8];
    tg_welford_reduce(c, m, m2, sc, sm, sm2, tg_size, sg, lane);

    if (tid == 0u) {
        float v = (c > 0.0f) ? (m2 / c) : 0.0f;
        mean_buf[g] = m;
        var_buf[g]  = v;
        if (write_max_var) max_var_buf[0] = v;
    }
}

// 2. unified surrogate evaluation (ppo / spo / hpo)

inline void dual_clip_bwd(
    uint flags,
    float surr,
    float adv,
    float dual_thresh,
    thread float& d_surr,
    thread float& d_adv_dual
) {
    d_surr = -1.0f;
    d_adv_dual = 0.0f;
    if ((flags & FLAG_DUAL_CLIP) && adv < 0.0f) {
        float dual_val = dual_thresh * adv;
        float w_s = (surr > dual_val) ? 1.0f : ((surr < dual_val) ? 0.0f : 0.5f);
        d_adv_dual = -(1.0f - w_s) * dual_thresh;
        d_surr = -w_s;
    }
}

inline void ppo_clip_bwd(
    float r,
    float adv,
    float lo,
    float hi,
    float d_surr,
    thread float& d_r,
    thread float& d_a
) {
    float r_clip = clamp(r, lo, hi);
    float surr1  = r * adv;
    float surr2  = r_clip * adv;
    float w1     = (surr1 < surr2) ? 1.0f : ((surr1 > surr2) ? 0.0f : 0.5f);
    float d_s1   = d_surr * w1;
    float d_s2   = d_surr * (1.0f - w1);
    float d_rc   = (r > lo && r < hi) ? 1.0f : 0.0f;

    d_r = (d_s1 + d_s2 * d_rc) * adv;
    d_a = d_s1 * r + d_s2 * r_clip;
}

inline float eval_surrogate_fwd(
    uint loss_mode,
    uint flags,
    float lr,
    float adv,
    float4 p0,   // (eps_low, eps_high, dual_clip_threshold, delight_temp)
    float4 p1,   // (clamp_low, clamp_high, target_scale_low, target_scale_high)
    float delight_lp
) {
    if (flags & FLAG_DELIGHTFUL) {
        adv = adv * sigmoid_f((-delight_lp * adv) / p0.w);
    }

    float lr_c = (flags & FLAG_HAS_CLAMP) ? clamp(lr, p1.x, p1.y) : lr;

    if (loss_mode == LOSS_PPO) {
        float r = exp(lr_c);
        float r_clip = clamp(r, 1.0f - p0.x, 1.0f + p0.y);
        float surr = min(r * adv, r_clip * adv);
        if ((flags & FLAG_DUAL_CLIP) && adv < 0.0f) {
            surr = max(surr, p0.z * adv);
        }
        return -surr;
    }

    if (loss_mode == LOSS_SPO) {
        float r = exp(lr_c);
        if ((flags & FLAG_ASYMMETRIC) && adv > 0.0f) {
            float r_clip = clamp(r, 1.0f - p0.x, 1.0f + p0.y);
            return -min(r * adv, r_clip * adv);
        }
        float eps = (r >= 1.0f) ? p0.y : p0.x;
        float diff = r - 1.0f;
        float surr = r * adv - (fabs(adv) * diff * diff) / (2.0f * eps);
        if ((flags & FLAG_DUAL_CLIP) && adv < 0.0f) {
            surr = max(surr, p0.z * adv);
        }
        return -surr;
    }

    // LOSS_HPO
    bool is_pos = (adv >= 0.0f);
    float eps   = is_pos ? p0.y : p0.x;
    float scale = is_pos ? p1.w : p1.z;
    float sgn   = is_pos ? 1.0f : -1.0f;
    float err   = lr_c - scale * eps * sgn;
    float aerr  = fabs(err);
    float huber = (aerr < eps) ? (0.5f * err * err / eps) : (aerr - 0.5f * eps);
    return fabs(adv) * huber;
}

inline void eval_surrogate_bwd(
    uint loss_mode,
    uint flags,
    float lr,
    float adv_in,
    float4 p0,
    float4 p1,
    float delight_lp,
    thread float& d_lr,
    thread float& d_adv
) {
    float gate = 1.0f;
    float adv  = adv_in;
    if (flags & FLAG_DELIGHTFUL) {
        gate = sigmoid_f((-delight_lp * adv_in) / p0.w);
        adv  = adv_in * gate;
    }

    bool has_clamp = (flags & FLAG_HAS_CLAMP) != 0u;
    float lr_c = has_clamp ? clamp(lr, p1.x, p1.y) : lr;

    if (loss_mode == LOSS_PPO || loss_mode == LOSS_SPO) {
        float r  = exp(lr_c);
        float lo = 1.0f - p0.x;
        float hi = 1.0f + p0.y;
        float d_r, d_a;

        if (loss_mode == LOSS_PPO) {
            float surr = min(r * adv, clamp(r, lo, hi) * adv);
            float d_surr, d_adv_dual;
            dual_clip_bwd(flags, surr, adv, p0.z, d_surr, d_adv_dual);
            ppo_clip_bwd(r, adv, lo, hi, d_surr, d_r, d_a);
            d_a += d_adv_dual;
        } else if ((flags & FLAG_ASYMMETRIC) && adv > 0.0f) {
            ppo_clip_bwd(r, adv, lo, hi, -1.0f, d_r, d_a);
        } else {
            float eps     = (r >= 1.0f) ? p0.y : p0.x;
            float diff    = r - 1.0f;
            float abs_adv = fabs(adv);
            float surr    = r * adv - (abs_adv * diff * diff) / (2.0f * eps);
            float d_surr, d_adv_dual;
            dual_clip_bwd(flags, surr, adv, p0.z, d_surr, d_adv_dual);
            float sgn_adv = (adv > 0.0f) ? 1.0f : ((adv < 0.0f) ? -1.0f : 0.0f);
            d_r = d_surr * (adv - abs_adv * diff / eps);
            d_a = d_surr * (r - sgn_adv * (diff * diff) / (2.0f * eps)) + d_adv_dual;
        }

        float d_lr_c = (d_r == 0.0f) ? 0.0f : (d_r * r);
        d_lr  = (has_clamp && (lr <= p1.x || lr >= p1.y)) ? 0.0f : d_lr_c;
        d_adv = d_a * gate;
        return;
    }

    // LOSS_HPO - straight-through log_ratio_clamp (d(lr_c)/d(lr) == 1)
    bool is_pos   = (adv >= 0.0f);
    float eps     = is_pos ? p0.y : p0.x;
    float scale   = is_pos ? p1.w : p1.z;
    float sgn     = is_pos ? 1.0f : -1.0f;
    float err     = lr_c - scale * eps * sgn;
    float aerr    = fabs(err);
    float huber   = (aerr < eps) ? (0.5f * err * err / eps) : (aerr - 0.5f * eps);
    float d_huber = (aerr < eps) ? (err / eps) : ((err > 0.0f) ? 1.0f : ((err < 0.0f) ? -1.0f : 0.0f));
    float sgn_adv = (adv > 0.0f) ? 1.0f : ((adv < 0.0f) ? -1.0f : 0.0f);

    d_lr  = fabs(adv) * d_huber;
    d_adv = (sgn_adv * huber) * gate;
}

inline float write_elem_bwd(
    ulong idx,
    float g,
    float adv,
    uint loss_mode,
    uint flags,
    bool need_lp,
    bool need_old_lp,
    float4 p0,
    float4 p1,
    device const float* lp_buf,
    device const float* old_lp_buf,
    device float* grad_lp,
    device float* grad_old_lp
) {
    float lp  = lp_buf[idx];
    float lr  = lp - old_lp_buf[idx];
    float dlp = (flags & FLAG_DELIGHT_USE_LR) ? lr : lp;
    float d_lr, d_a;
    eval_surrogate_bwd(loss_mode, flags, lr, adv, p0, p1, dlp, d_lr, d_a);
    float gl = g * d_lr;
    if (need_lp)     grad_lp[idx]     = gl;
    if (need_old_lp) grad_old_lp[idx] = -gl;
    return g * d_a;
}

// 3a. unreduced actor loss forward (mask == None)

kernel void actor_loss_unreduced_fwd(
    device const float* lp_buf       [[buffer(0)]],
    device const float* old_lp_buf   [[buffer(1)]],
    device const float* adv_buf      [[buffer(2)]],
    device const float* mean_buf     [[buffer(3)]],
    device const float* var_buf      [[buffer(4)]],
    device const float* max_var_buf  [[buffer(5)]],
    device float*       out_buf      [[buffer(6)]],
    constant ulong4&    dims         [[buffer(7)]],   // (num_steps, action_dim, num_groups, inner_stride)
    constant ulong4&    modes        [[buffer(8)]],   // (loss_mode, action_mode, flags, 0)
    constant float4&    p0           [[buffer(9)]],
    constant float4&    p1           [[buffer(10)]],
    constant float4&    p2           [[buffer(11)]],  // (min_var, 0, 0, 0)
    uint gid                         [[thread_position_in_grid]]
) {
    ulong num_steps = dims.x;
    ulong i = (ulong)gid;
    if (i >= num_steps) return;

    uint loss_mode   = (uint)modes.x;
    uint action_mode = (uint)modes.y;
    uint flags       = (uint)modes.z;

    if ((flags & FLAG_HAS_MIN_VAR) && (max_var_buf[0] <= p2.x)) {
        out_buf[i] = 0.0f;
        return;
    }

    ulong action_dim = dims.y;
    ulong num_groups = dims.z;
    ulong inner      = dims.w;
    float adv = normalize_adv_f(adv_buf[i], i, flags, num_groups, inner, mean_buf, var_buf);

    if (action_mode == ACTION_NONE) {
        float lp  = lp_buf[i];
        float lr  = lp - old_lp_buf[i];
        float dlp = (flags & FLAG_DELIGHT_USE_LR) ? lr : lp;
        out_buf[i] = eval_surrogate_fwd(loss_mode, flags, lr, adv, p0, p1, dlp);
    } else if (action_mode == ACTION_SUM) {
        float lp_sum, old_sum;
        sum_action_dim(lp_buf, old_lp_buf, i * action_dim, action_dim, lp_sum, old_sum);
        float lr  = lp_sum - old_sum;
        float dlp = (flags & FLAG_DELIGHT_USE_LR) ? lr : lp_sum;
        out_buf[i] = eval_surrogate_fwd(loss_mode, flags, lr, adv, p0, p1, dlp);
    } else {
        ulong base = i * action_dim;
        float acc = 0.0f;
        for (ulong a = 0u; a < action_dim; ++a) {
            float lp  = lp_buf[base + a];
            float lr  = lp - old_lp_buf[base + a];
            float dlp = (flags & FLAG_DELIGHT_USE_LR) ? lr : lp;
            acc += eval_surrogate_fwd(loss_mode, flags, lr, adv, p0, p1, dlp);
        }
        out_buf[i] = acc / (float)action_dim;
    }
}

// 3b. fused masked actor loss forward (mask != None -> scalar loss + inv_den)

kernel void actor_loss_masked_fwd(
    device const float* lp_buf       [[buffer(0)]],
    device const float* old_lp_buf   [[buffer(1)]],
    device const float* adv_buf      [[buffer(2)]],
    device const uchar* mask_bool    [[buffer(3)]],
    device const float* mask_f32     [[buffer(4)]],
    device const float* mean_buf     [[buffer(5)]],
    device const float* var_buf      [[buffer(6)]],
    device const float* max_var_buf  [[buffer(7)]],
    device float*       out_buf      [[buffer(8)]],
    device float*       inv_den_buf  [[buffer(9)]],
    device float*       part_num     [[buffer(10)]],
    device float*       part_den     [[buffer(11)]],
    constant ulong4&    dims         [[buffer(12)]],  // (num_steps, action_dim, num_groups, inner_stride)
    constant ulong4&    modes        [[buffer(13)]],  // (loss_mode, action_mode, mask_mode, flags)
    constant ulong4&    grid_info    [[buffer(14)]],  // (num_blocks, 0, 0, 0)
    constant float4&    p0           [[buffer(15)]],
    constant float4&    p1           [[buffer(16)]],
    constant float4&    p2           [[buffer(17)]],  // (min_var, 0, 0, 0)
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    ulong num_steps  = dims.x;
    ulong action_dim = dims.y;
    ulong num_groups = dims.z;
    ulong inner      = dims.w;

    uint loss_mode   = (uint)modes.x;
    uint action_mode = (uint)modes.y;
    uint mask_mode   = (uint)modes.z;
    uint flags       = (uint)modes.w;
    ulong num_blocks = grid_info.x;
    ulong bid        = (ulong)tgid;

    bool skip = ((flags & FLAG_HAS_MIN_VAR) != 0u) && (max_var_buf[0] <= p2.x);

    float local_num = 0.0f;
    float local_den = 0.0f;

    if (!skip) {
        ulong stride = num_blocks * (ulong)tg_size;

        if (action_mode == ACTION_PER_DIM) {
            ulong total = num_steps * action_dim;
            float inv_a = 1.0f / (float)action_dim;
            for (ulong idx = bid * (ulong)tg_size + (ulong)tid; idx < total; idx += stride) {
                ulong i = idx / action_dim;
                ulong a = idx - i * action_dim;
                float w = load_mask_weight(i, mask_mode, mask_bool, mask_f32);
                if (a == 0u) local_den += w;
                if (w != 0.0f) {
                    float adv = normalize_adv_f(adv_buf[i], i, flags, num_groups, inner, mean_buf, var_buf);
                    float lp  = lp_buf[idx];
                    float lr  = lp - old_lp_buf[idx];
                    float dlp = (flags & FLAG_DELIGHT_USE_LR) ? lr : lp;
                    local_num += (w * inv_a) * eval_surrogate_fwd(loss_mode, flags, lr, adv, p0, p1, dlp);
                }
            }
        } else if (action_mode == ACTION_SUM) {
            for (ulong i = bid * (ulong)tg_size + (ulong)tid; i < num_steps; i += stride) {
                float w = load_mask_weight(i, mask_mode, mask_bool, mask_f32);
                local_den += w;
                if (w != 0.0f) {
                    float adv = normalize_adv_f(adv_buf[i], i, flags, num_groups, inner, mean_buf, var_buf);
                    float lp_sum, old_sum;
                    sum_action_dim(lp_buf, old_lp_buf, i * action_dim, action_dim, lp_sum, old_sum);
                    float lr  = lp_sum - old_sum;
                    float dlp = (flags & FLAG_DELIGHT_USE_LR) ? lr : lp_sum;
                    local_num += w * eval_surrogate_fwd(loss_mode, flags, lr, adv, p0, p1, dlp);
                }
            }
        } else {
            for (ulong i = bid * (ulong)tg_size + (ulong)tid; i < num_steps; i += stride) {
                float w = load_mask_weight(i, mask_mode, mask_bool, mask_f32);
                local_den += w;
                if (w != 0.0f) {
                    float adv = normalize_adv_f(adv_buf[i], i, flags, num_groups, inner, mean_buf, var_buf);
                    float lp  = lp_buf[i];
                    float lr  = lp - old_lp_buf[i];
                    float dlp = (flags & FLAG_DELIGHT_USE_LR) ? lr : lp;
                    local_num += w * eval_surrogate_fwd(loss_mode, flags, lr, adv, p0, p1, dlp);
                }
            }
        }
    }

    threadgroup float scratch[2][8];
    float acc[2] = {local_num, local_den};
    tg_sum_n<2>(acc, scratch, tg_size, sg, lane);

    if (tid == 0u) {
        if (num_blocks == 1u) {
            write_masked_result(skip, acc[0], acc[1], out_buf, inv_den_buf);
        } else {
            part_num[bid] = acc[0];
            part_den[bid] = acc[1];
        }
    }
}

kernel void masked_reduce_finalize(
    device const float* part_num     [[buffer(0)]],
    device const float* part_den     [[buffer(1)]],
    device const float* max_var_buf  [[buffer(2)]],
    device float*       out_buf      [[buffer(3)]],
    device float*       inv_den_buf  [[buffer(4)]],
    constant ulong4&    dims         [[buffer(5)]],  // (num_blocks, flags, 0, 0)
    constant float4&    p2           [[buffer(6)]],  // (min_var, 0, 0, 0)
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    ulong num_blocks = dims.x;
    uint flags       = (uint)dims.y;
    bool skip        = ((flags & FLAG_HAS_MIN_VAR) != 0u) && (max_var_buf[0] <= p2.x);

    float ln = 0.0f, ld = 0.0f;
    if (!skip) {
        for (ulong k = (ulong)tid; k < num_blocks; k += (ulong)tg_size) {
            ln += part_num[k];
            ld += part_den[k];
        }
    }

    threadgroup float scratch[2][8];
    float acc[2] = {ln, ld};
    tg_sum_n<2>(acc, scratch, tg_size, sg, lane);

    if (tid == 0u) {
        write_masked_result(skip, acc[0], acc[1], out_buf, inv_den_buf);
    }
}

// 4. unified actor loss backward

kernel void actor_loss_bwd(
    device const float* grad_out_buf [[buffer(0)]],
    device const float* lp_buf       [[buffer(1)]],
    device const float* old_lp_buf   [[buffer(2)]],
    device const float* adv_buf      [[buffer(3)]],
    device const uchar* mask_bool    [[buffer(4)]],
    device const float* mask_f32     [[buffer(5)]],
    device const float* mean_buf     [[buffer(6)]],
    device const float* var_buf      [[buffer(7)]],
    device const float* max_var_buf  [[buffer(8)]],
    device const float* inv_den_buf  [[buffer(9)]],
    device float*       grad_lp      [[buffer(10)]],
    device float*       grad_old_lp  [[buffer(11)]],
    device float*       grad_adv     [[buffer(12)]],
    constant ulong4&    dims         [[buffer(13)]],  // (num_steps, action_dim, num_groups, inner_stride)
    constant ulong4&    modes        [[buffer(14)]],  // (loss_mode, action_mode, mask_mode, flags)
    constant ulong4&    bwd_info     [[buffer(15)]],  // (need_flags, flat_per_dim, 0, 0)
    constant float4&    p0           [[buffer(16)]],
    constant float4&    p1           [[buffer(17)]],
    constant float4&    p2           [[buffer(18)]],  // (min_var, 0, 0, 0)
    uint gid                         [[thread_position_in_grid]]
) {
    ulong num_steps  = dims.x;
    ulong action_dim = dims.y;
    ulong num_groups = dims.z;
    ulong inner      = dims.w;

    uint loss_mode    = (uint)modes.x;
    uint action_mode  = (uint)modes.y;
    uint mask_mode    = (uint)modes.z;
    uint flags        = (uint)modes.w;
    uint need_flags   = (uint)bwd_info.x;
    bool flat_per_dim = (bwd_info.y != 0u);

    bool need_lp     = (need_flags & BWD_NEED_LP) != 0u;
    bool need_old_lp = (need_flags & BWD_NEED_OLD_LP) != 0u;
    bool need_adv    = (need_flags & BWD_NEED_ADV) != 0u;
    bool skip        = ((flags & FLAG_HAS_MIN_VAR) != 0u) && (max_var_buf[0] <= p2.x);

    if (flat_per_dim) {
        ulong idx = (ulong)gid;
        if (idx >= num_steps * action_dim) return;

        ulong i = idx / action_dim;
        float g = 0.0f;
        bool zero_out = skip;
        if (!zero_out) {
            if (mask_mode != MASK_NONE) {
                float w = load_mask_weight(i, mask_mode, mask_bool, mask_f32);
                if (w == 0.0f) zero_out = true;
                else           g = (grad_out_buf[0] * w * inv_den_buf[0]) / (float)action_dim;
            } else {
                g = grad_out_buf[i] / (float)action_dim;
            }
        }
        if (zero_out) {
            if (need_lp)     grad_lp[idx]     = 0.0f;
            if (need_old_lp) grad_old_lp[idx] = 0.0f;
            return;
        }

        float adv = normalize_adv_f(adv_buf[i], i, flags, num_groups, inner, mean_buf, var_buf);
        write_elem_bwd(idx, g, adv, loss_mode, flags, need_lp, need_old_lp, p0, p1, lp_buf, old_lp_buf, grad_lp, grad_old_lp);
        return;
    }

    ulong i = (ulong)gid;
    if (i >= num_steps) return;

    float g = 0.0f;
    bool zero_out = skip;
    if (!zero_out) {
        if (mask_mode != MASK_NONE) {
            float w = load_mask_weight(i, mask_mode, mask_bool, mask_f32);
            if (w == 0.0f) zero_out = true;
            else           g = grad_out_buf[0] * w * inv_den_buf[0];
        } else {
            g = grad_out_buf[i];
        }
    }

    if (zero_out) {
        if (action_mode == ACTION_NONE) {
            if (need_lp)     grad_lp[i]     = 0.0f;
            if (need_old_lp) grad_old_lp[i] = 0.0f;
        } else {
            ulong base = i * action_dim;
            for (ulong a = 0u; a < action_dim; ++a) {
                if (need_lp)     grad_lp[base + a]     = 0.0f;
                if (need_old_lp) grad_old_lp[base + a] = 0.0f;
            }
        }
        if (need_adv) grad_adv[i] = 0.0f;
        return;
    }

    float adv = normalize_adv_f(adv_buf[i], i, flags, num_groups, inner, mean_buf, var_buf);

    if (action_mode == ACTION_NONE) {
        float ga = write_elem_bwd(i, g, adv, loss_mode, flags, need_lp, need_old_lp, p0, p1, lp_buf, old_lp_buf, grad_lp, grad_old_lp);
        if (need_adv) grad_adv[i] = ga;
    } else if (action_mode == ACTION_SUM) {
        ulong base = i * action_dim;
        float lp_sum, old_sum;
        sum_action_dim(lp_buf, old_lp_buf, base, action_dim, lp_sum, old_sum);
        float lr  = lp_sum - old_sum;
        float dlp = (flags & FLAG_DELIGHT_USE_LR) ? lr : lp_sum;
        float d_lr, d_a;
        eval_surrogate_bwd(loss_mode, flags, lr, adv, p0, p1, dlp, d_lr, d_a);
        float gl = g * d_lr;
        for (ulong a = 0u; a < action_dim; ++a) {
            if (need_lp)     grad_lp[base + a]     = gl;
            if (need_old_lp) grad_old_lp[base + a] = -gl;
        }
        if (need_adv) grad_adv[i] = g * d_a;
    } else {
        ulong base = i * action_dim;
        float g_elem = g / (float)action_dim;
        float ga_acc = 0.0f;
        for (ulong a = 0u; a < action_dim; ++a) {
            ga_acc += write_elem_bwd(base + a, g_elem, adv, loss_mode, flags, need_lp, need_old_lp, p0, p1, lp_buf, old_lp_buf, grad_lp, grad_old_lp);
        }
        if (need_adv) grad_adv[i] = ga_acc;
    }
}

// 5. sequence-wise (gspo) fused reduction & backward scatter

kernel void seq_reduce_fwd(
    device const float* lp_buf        [[buffer(0)]],
    device const float* old_lp_buf    [[buffer(1)]],
    device const float* adv_buf       [[buffer(2)]],
    device const uchar* mask_bool     [[buffer(3)]],
    device const float* mask_f32      [[buffer(4)]],
    device float*       seq_lr_buf    [[buffer(5)]],
    device float*       seq_adv_buf   [[buffer(6)]],
    device float*       seq_inv_den   [[buffer(7)]],
    device uchar*       seq_mask_buf  [[buffer(8)]],
    constant ulong4&    dims          [[buffer(9)]],   // (B, T, A, A_eff)
    constant ulong4&    modes         [[buffer(10)]],  // (action_mode, mask_mode, adv_is_per_token, adv_has_a)
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint2 tg_size_2                   [[threads_per_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint tg_size = tg_size_2.x;
    ulong B      = dims.x;
    ulong T      = dims.y;
    ulong A      = dims.z;
    ulong A_eff  = dims.w;

    ulong b     = (ulong)tgid.x;
    ulong a_eff = (ulong)tgid.y;
    if (b >= B || a_eff >= A_eff) return;

    uint action_mode      = (uint)modes.x;
    uint mask_mode        = (uint)modes.y;
    bool adv_is_per_token = (modes.z != 0u);
    bool adv_has_a        = (modes.w != 0u);

    float lr_num  = 0.0f;
    float den     = 0.0f;
    float adv_num = 0.0f;
    float any_v   = 0.0f;

    ulong mask_row = b * T;
    ulong lp_row   = b * T * A;
    bool do_adv    = adv_is_per_token && (adv_has_a || a_eff == 0u);

    for (ulong t = (ulong)tid; t < T; t += (ulong)tg_size) {
        float w = load_mask_weight(mask_row + t, mask_mode, mask_bool, mask_f32);
        if (mask_mode == MASK_NONE || w != 0.0f) {
            any_v = 1.0f;
            den += w;
            float diff = 0.0f;
            if (action_mode == ACTION_SUM) {
                ulong base = lp_row + t * A;
                for (ulong a = 0u; a < A; ++a) {
                    diff += lp_buf[base + a] - old_lp_buf[base + a];
                }
            } else {
                ulong idx = lp_row + t * A + a_eff;
                diff = lp_buf[idx] - old_lp_buf[idx];
            }
            lr_num += w * diff;

            if (do_adv) {
                ulong adv_idx = adv_has_a ? (lp_row + t * A + a_eff) : (mask_row + t);
                adv_num += w * adv_buf[adv_idx];
            }
        }
    }

    threadgroup float scratch[4][8];
    float acc[4] = {lr_num, den, any_v, adv_num};
    tg_sum_n<4>(acc, scratch, tg_size, sg, lane);

    if (tid == 0u) {
        float eff_den = (mask_mode == MASK_NONE) ? (float)T : max(acc[1], MASKED_MEAN_EPS);
        float inv_den = 1.0f / eff_den;
        seq_lr_buf[b * A_eff + a_eff] = acc[0] * inv_den;
        if (a_eff == 0u) {
            seq_inv_den[b] = inv_den;
            if (mask_mode != MASK_NONE) {
                seq_mask_buf[b] = (acc[2] > 0.5f) ? 1u : 0u;
            }
        }
        if (do_adv) {
            if (adv_has_a) seq_adv_buf[b * A + a_eff] = acc[3] * inv_den;
            else           seq_adv_buf[b]             = acc[3] * inv_den;
        }
    }
}

kernel void seq_scatter_bwd(
    device const float* grad_seq_lr  [[buffer(0)]],
    device const float* grad_seq_adv [[buffer(1)]],
    device const float* seq_inv_den  [[buffer(2)]],
    device const uchar* mask_bool    [[buffer(3)]],
    device const float* mask_f32     [[buffer(4)]],
    device float*       grad_lp      [[buffer(5)]],
    device float*       grad_old_lp  [[buffer(6)]],
    device float*       grad_adv     [[buffer(7)]],
    constant ulong4&    dims         [[buffer(8)]],   // (B, T, A, A_eff)
    constant ulong4&    modes        [[buffer(9)]],   // (mask_mode, need_flags, adv_is_per_token, adv_has_a)
    uint gid                         [[thread_position_in_grid]]
) {
    ulong B     = dims.x;
    ulong T     = dims.y;
    ulong A     = dims.z;
    ulong A_eff = dims.w;
    ulong idx   = (ulong)gid;
    if (idx >= B * T * A) return;

    uint mask_mode        = (uint)modes.x;
    uint need_flags       = (uint)modes.y;
    bool adv_is_per_token = (modes.z != 0u);
    bool adv_has_a        = (modes.w != 0u);

    ulong a  = idx % A;
    ulong bt = idx / A;
    ulong b  = bt / T;

    float w     = load_mask_weight(bt, mask_mode, mask_bool, mask_f32);
    bool active = (mask_mode == MASK_NONE) || (w != 0.0f);
    float scale = active ? (w * seq_inv_den[b]) : 0.0f;

    ulong a_eff = (A_eff > 1u) ? a : 0u;
    float gl    = active ? (grad_seq_lr[b * A_eff + a_eff] * scale) : 0.0f;

    if (need_flags & BWD_NEED_LP)     grad_lp[idx]     = gl;
    if (need_flags & BWD_NEED_OLD_LP) grad_old_lp[idx] = -gl;

    if ((need_flags & BWD_NEED_ADV) && adv_is_per_token) {
        if (adv_has_a) {
            grad_adv[idx] = active ? (grad_seq_adv[b * A + a] * scale) : 0.0f;
        } else if (a == 0u) {
            grad_adv[bt] = active ? (grad_seq_adv[b] * scale) : 0.0f;
        }
    }
}
"""

@lru_cache(maxsize = 1)
def compile_ppo_lib():
    return torch.mps.compile_shader(METAL_SOURCE)

# metal backend primitives

def _mps_welford_stats(
    adv: Tensor,
    mask: Tensor | None,
    mask_mode: int,
    num_groups: int,
    inner_stride: int,
    need_max_var: bool
) -> tuple[Tensor, Tensor, Tensor]:
    lib = compile_ppo_lib()
    dev = adv.device
    group_elems = adv.numel() // num_groups
    bpg, tg_size = select_reduce_grid(group_elems)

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

    mask_b, mask_f = mask_bufs(mask, mask_mode, dev)

    lib.stats_stage1(
        adv, mask_b, mask_f,
        mean_buf, var_buf, max_var_buf,
        part_c, part_m, part_m2,
        (group_elems, bpg, num_groups, inner_stride),
        (mask_mode, int(write_single_max), 0, 0),
        threads = (bpg * tg_size, num_groups),
        group_size = (tg_size, 1)
    )

    if bpg > 1:
        tg2 = select_tg_size(bpg)
        lib.stats_stage2(
            part_c, part_m, part_m2,
            mean_buf, var_buf, max_var_buf,
            (bpg, num_groups, int(write_single_max), 0),
            threads = (num_groups * tg2,),
            group_size = (tg2,)
        )

    if need_max_var and num_groups > 1:
        max_var_buf = var_buf.amax().reshape(1)

    return mean_buf, var_buf, max_var_buf

def _mps_actor_loss_fwd(
    lp: Tensor,
    old_lp: Tensor,
    adv: Tensor,
    mask: Tensor | None,
    mean_buf: Tensor,
    var_buf: Tensor,
    max_var_buf: Tensor,
    spec: ActorSpec
) -> tuple[Tensor, Tensor]:
    lib = compile_ppo_lib()
    dev = lp.device
    dims = (spec.num_steps, spec.action_dim, spec.num_groups, spec.inner_stride)
    p0, p1, p2 = spec.params.p0, spec.params.p1, spec.params.p2

    if spec.mask_mode == MASK_NONE:
        out = torch.empty(spec.num_steps, device = dev, dtype = torch.float32)
        tg = min(256, max(1, spec.num_steps))
        lib.actor_loss_unreduced_fwd(
            lp, old_lp, adv, mean_buf, var_buf, max_var_buf, out,
            dims, (spec.loss_mode, spec.action_mode, spec.flags, 0),
            p0, p1, p2,
            threads = (spec.num_steps,),
            group_size = (tg,)
        )
        return out, dummy_buf(dev)

    total_work = spec.num_steps * spec.action_dim if spec.action_mode == ACTION_PER_DIM else spec.num_steps
    num_blocks, tg_size = select_reduce_grid(total_work)

    out = torch.empty(1, device = dev, dtype = torch.float32)
    inv_den = torch.empty(1, device = dev, dtype = torch.float32)

    if num_blocks == 1:
        part_num = part_den = dummy_buf(dev)
    else:
        part_num = torch.empty(num_blocks, device = dev, dtype = torch.float32)
        part_den = torch.empty(num_blocks, device = dev, dtype = torch.float32)

    mask_b, mask_f = mask_bufs(mask, spec.mask_mode, dev)

    lib.actor_loss_masked_fwd(
        lp, old_lp, adv, mask_b, mask_f,
        mean_buf, var_buf, max_var_buf,
        out, inv_den, part_num, part_den,
        dims,
        (spec.loss_mode, spec.action_mode, spec.mask_mode, spec.flags),
        (num_blocks, 0, 0, 0),
        p0, p1, p2,
        threads = (num_blocks * tg_size,),
        group_size = (tg_size,)
    )

    if num_blocks > 1:
        tg2 = select_tg_size(num_blocks)
        lib.masked_reduce_finalize(
            part_num, part_den, max_var_buf, out, inv_den,
            (num_blocks, spec.flags, 0, 0), p2,
            threads = (tg2,),
            group_size = (tg2,)
        )

    return out.squeeze(0), inv_den

def _mps_actor_loss_bwd(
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
    need_flags = bwd_need_flags(need_lp, need_old_lp, need_adv)
    if not need_flags:
        return None, None, None

    lib = compile_ppo_lib()
    dev = lp.device
    grad_out_c = grad_out.float().contiguous().reshape(-1)
    grad_lp = torch.empty_like(lp) if need_lp else dummy_buf(dev)
    grad_old_lp = torch.empty_like(old_lp) if need_old_lp else dummy_buf(dev)
    grad_adv = torch.empty_like(adv) if need_adv else dummy_buf(dev)

    flat_per_dim = (spec.action_mode == ACTION_PER_DIM) and (not need_adv)
    total_threads = spec.num_steps * spec.action_dim if flat_per_dim else spec.num_steps
    tg = min(256, max(1, total_threads))
    mask_b, mask_f = mask_bufs(mask, spec.mask_mode, dev)

    lib.actor_loss_bwd(
        grad_out_c, lp, old_lp, adv, mask_b, mask_f,
        mean_buf, var_buf, max_var_buf, inv_den,
        grad_lp, grad_old_lp, grad_adv,
        (spec.num_steps, spec.action_dim, spec.num_groups, spec.inner_stride),
        (spec.loss_mode, spec.action_mode, spec.mask_mode, spec.flags),
        (need_flags, int(flat_per_dim), 0, 0),
        spec.params.p0, spec.params.p1, spec.params.p2,
        threads = (total_threads,),
        group_size = (tg,)
    )

    return (
        grad_lp if need_lp else None,
        grad_old_lp if need_old_lp else None,
        grad_adv if need_adv else None
    )

def _mps_seq_reduce_fwd(
    lp: Tensor,
    old_lp: Tensor,
    adv: Tensor,
    mask: Tensor | None,
    spec: SeqSpec
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    lib = compile_ppo_lib()
    dev = lp.device
    tg_t = select_tg_size(spec.seq_len)

    seq_lr = torch.empty((spec.batch_size, spec.a_eff), device = dev, dtype = torch.float32)
    seq_inv_den = torch.empty(spec.batch_size, device = dev, dtype = torch.float32)
    seq_mask = torch.empty(spec.batch_size, device = dev, dtype = torch.bool) if spec.mask_mode != MASK_NONE else dummy_buf(dev, torch.bool)
    seq_adv = torch.empty((spec.batch_size, spec.action_dim if spec.adv_has_action_dim else 1), device = dev, dtype = torch.float32) if spec.adv_is_per_token else adv

    mask_b, mask_f = mask_bufs(mask, spec.mask_mode, dev)

    lib.seq_reduce_fwd(
        lp, old_lp, adv, mask_b, mask_f,
        seq_lr, seq_adv, seq_inv_den, seq_mask,
        (spec.batch_size, spec.seq_len, spec.action_dim, spec.a_eff),
        (spec.action_mode, spec.mask_mode, int(spec.adv_is_per_token), int(spec.adv_has_action_dim)),
        threads = (spec.batch_size * tg_t, spec.a_eff),
        group_size = (tg_t, 1)
    )
    return seq_lr, seq_adv, seq_inv_den, seq_mask

def _mps_seq_scatter_bwd(
    grad_seq_lr: Tensor | None,
    grad_seq_adv: Tensor | None,
    seq_inv_den: Tensor,
    mask: Tensor | None,
    spec: SeqSpec,
    need_lp: bool,
    need_old_lp: bool,
    need_adv_tok: bool
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    need_flags = bwd_need_flags(need_lp, need_old_lp, need_adv_tok)
    if not need_flags:
        return None, None, None

    lib = compile_ppo_lib()
    dev = seq_inv_den.device
    total = spec.batch_size * spec.seq_len * spec.action_dim
    grad_lp = torch.empty((spec.batch_size, spec.seq_len, spec.action_dim), device = dev, dtype = torch.float32) if need_lp else dummy_buf(dev)
    grad_old_lp = torch.empty((spec.batch_size, spec.seq_len, spec.action_dim), device = dev, dtype = torch.float32) if need_old_lp else dummy_buf(dev)
    grad_adv = torch.empty((spec.batch_size, spec.seq_len, spec.action_dim if spec.adv_has_action_dim else 1), device = dev, dtype = torch.float32) if need_adv_tok else dummy_buf(dev)

    mask_b, mask_f = mask_bufs(mask, spec.mask_mode, dev)
    tg = min(256, max(1, total))

    lib.seq_scatter_bwd(
        grad_seq_lr if exists(grad_seq_lr) else dummy_buf(dev),
        grad_seq_adv if exists(grad_seq_adv) else dummy_buf(dev),
        seq_inv_den, mask_b, mask_f,
        grad_lp, grad_old_lp, grad_adv,
        (spec.batch_size, spec.seq_len, spec.action_dim, spec.a_eff),
        (spec.mask_mode, need_flags, int(spec.adv_is_per_token), int(spec.adv_has_action_dim)),
        threads = (total,),
        group_size = (tg,)
    )
    return (
        grad_lp if need_lp else None,
        grad_old_lp if need_old_lp else None,
        grad_adv if need_adv_tok else None
    )

MPS_BACKEND = KernelBackend(
    welford_stats = _mps_welford_stats,
    actor_loss_fwd = _mps_actor_loss_fwd,
    actor_loss_bwd = _mps_actor_loss_bwd,
    seq_reduce_fwd = _mps_seq_reduce_fwd,
    seq_scatter_bwd = _mps_seq_scatter_bwd
)

# public api & backend dispatch aliases

mps_ppo_actor_loss, mps_spo_actor_loss, mps_hpo_actor_loss = make_actor_losses(MPS_BACKEND, 'mps')

can_use        = can_use_mps
ppo_actor_loss = mps_ppo_actor_loss
spo_actor_loss = mps_spo_actor_loss
hpo_actor_loss = mps_hpo_actor_loss
