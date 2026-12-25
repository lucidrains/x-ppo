import math
from functools import partial

import pytest
import torch

from x_ppo import (
    grouped_actor_loss,
    hpo_actor_loss,
    is_fused_kernel_available,
    is_mps_kernel_available,
    ppo_actor_loss,
    spo_actor_loss,
)
from x_ppo.kernels import (
    mps_hpo_actor_loss,
    mps_ppo_actor_loss,
    mps_spo_actor_loss,
)

pytestmark = pytest.mark.skipif(
    not is_mps_kernel_available(),
    reason = 'MPS Metal shader compilation not available'
)

param = pytest.mark.parametrize

def assert_loss_and_grads_close(
    loss_fn,
    lp,
    old_lp,
    adv,
    *,
    mask = None,
    atol = 2e-5,
    rtol = 2e-5,
    check_old_and_adv_grads = True,
    return_stats = False,
    **kwargs
):
    lp_f = lp.detach().clone().requires_grad_(True)
    old_f = old_lp.detach().clone().requires_grad_(check_old_and_adv_grads)
    adv_f = adv.detach().clone().requires_grad_(check_old_and_adv_grads and not kwargs.get('normalize_advantages', False))

    lp_r = lp.detach().clone().requires_grad_(True)
    old_r = old_lp.detach().clone().requires_grad_(check_old_and_adv_grads)
    adv_r = adv.detach().clone().requires_grad_(check_old_and_adv_grads and not kwargs.get('normalize_advantages', False))

    out_f = loss_fn(lp_f, old_f, adv_f, mask = mask, return_stats = return_stats, use_fused_kernel = True, **kwargs)
    out_r = loss_fn(lp_r, old_r, adv_r, mask = mask, return_stats = return_stats, use_fused_kernel = False, **kwargs)

    if return_stats:
        loss_f, stats_f = out_f
        loss_r, stats_r = out_r
        assert stats_f.mean.shape == stats_r.mean.shape
        assert stats_f.var.shape == stats_r.var.shape
        assert torch.allclose(stats_f.mean, stats_r.mean, atol = atol, rtol = rtol)
        assert torch.allclose(stats_f.var, stats_r.var, atol = atol, rtol = rtol)
    else:
        loss_f, loss_r = out_f, out_r

    assert loss_f.shape == loss_r.shape and loss_f.dtype == loss_r.dtype
    assert torch.isfinite(loss_f).all()
    assert torch.allclose(loss_f, loss_r, atol = atol, rtol = rtol)

    grad_out = torch.randn_like(loss_f)
    loss_f.backward(grad_out)
    loss_r.backward(grad_out)

    assert lp_f.grad is not None and torch.isfinite(lp_f.grad).all()
    assert torch.allclose(lp_f.grad, lp_r.grad, atol = atol, rtol = rtol)

    if check_old_and_adv_grads:
        assert old_f.grad is not None and torch.isfinite(old_f.grad).all()
        assert torch.allclose(old_f.grad, old_r.grad, atol = atol, rtol = rtol)

    if adv_f.requires_grad:
        assert adv_f.grad is not None and torch.isfinite(adv_f.grad).all()
        assert torch.allclose(adv_f.grad, adv_r.grad, atol = atol, rtol = rtol)

# 1. PPO / SPO / HPO core matrix across flags and mask types

@param('loss_fn', (ppo_actor_loss, spo_actor_loss, partial(spo_actor_loss, asymmetric = True)))
@param('eps_clip', (0.2, (0.15, 0.3)))
@param('dual_clip', (False, True))
@param('normalize_advantages', (False, True))
@param('delightful', (False, True))
@param('log_ratio_clamp', (None, (-2.0, 2.0)))
@param('mask_kind', ('none', 'bool', 'float'))
def test_mps_ppo_spo_parity(loss_fn, eps_clip, dual_clip, normalize_advantages, delightful, log_ratio_clamp, mask_kind):
    torch.manual_seed(0)
    dev = 'mps'
    lp = torch.randn(16, 37, device = dev) * 1.2
    old_lp = torch.randn(16, 37, device = dev) * 1.2
    adv = torch.randn(16, 37, device = dev) * 3.0 + 1.5

    if mask_kind == 'none':
        mask = None
    elif mask_kind == 'bool':
        mask = torch.rand(16, 37, device = dev) > 0.25
    else:
        mask = torch.rand(16, 37, device = dev) * (torch.rand(16, 37, device = dev) > 0.2).float()

    assert_loss_and_grads_close(
        loss_fn, lp, old_lp, adv,
        mask = mask,
        eps_clip = eps_clip,
        dual_clip = dual_clip,
        normalize_advantages = normalize_advantages,
        delightful = delightful,
        delight_temp = 1.5,
        log_ratio_clamp = log_ratio_clamp,
        return_stats = True
    )

@param('eps_clip', (0.2, (0.15, 0.28)))
@param('target_scale', (1.25, (1.1, 1.8)))
@param('normalize_advantages', (False, True))
@param('delightful', (False, True))
@param('log_ratio_clamp', (None, (-1.5, 1.5)))
@param('mask_kind', ('none', 'bool', 'float'))
def test_mps_hpo_parity(eps_clip, target_scale, normalize_advantages, delightful, log_ratio_clamp, mask_kind):
    torch.manual_seed(1)
    dev = 'mps'
    lp = torch.randn(16, 37, device = dev) * 1.5
    old_lp = torch.randn(16, 37, device = dev) * 1.5
    adv = torch.randn(16, 37, device = dev) * 2.5 - 0.5

    if mask_kind == 'none':
        mask = None
    elif mask_kind == 'bool':
        mask = torch.rand(16, 37, device = dev) > 0.25
    else:
        mask = torch.rand(16, 37, device = dev)

    assert_loss_and_grads_close(
        hpo_actor_loss, lp, old_lp, adv,
        mask = mask,
        eps_clip = eps_clip,
        target_scale = target_scale,
        normalize_advantages = normalize_advantages,
        delightful = delightful,
        delight_temp = 0.8,
        log_ratio_clamp = log_ratio_clamp,
        return_stats = True
    )

# 2. Large tensors hitting multi-block 2-stage Welford & masked-mean reductions (N > 4096)

@param('loss_fn', (ppo_actor_loss, spo_actor_loss, hpo_actor_loss))
@param('normalize_advantages', (False, True))
@param('mask_kind', ('none', 'bool', 'float'))
@param('action_dim', (0, 6))
@param('per_action_dim', (False, True))
def test_mps_large_two_stage_reduction(loss_fn, normalize_advantages, mask_kind, action_dim, per_action_dim):
    if action_dim == 0 and per_action_dim:
        pytest.skip('redundant')

    torch.manual_seed(2)
    dev = 'mps'
    b, t = 128, 83  # 10,624 > 4096 -> triggers 2-stage reductions
    lp_shape = (b, t, action_dim) if action_dim else (b, t)
    lp = torch.randn(*lp_shape, device = dev) * 0.4
    old_lp = torch.randn(*lp_shape, device = dev) * 0.4
    adv = torch.randn(b, t, device = dev) * 2.0 + 3.0

    if mask_kind == 'none':
        mask = None
    elif mask_kind == 'bool':
        mask = torch.rand(b, t, device = dev) > 0.2
    else:
        mask = torch.rand(b, t, device = dev)

    assert_loss_and_grads_close(
        loss_fn, lp, old_lp, adv,
        mask = mask,
        normalize_advantages = normalize_advantages,
        per_action_dim = per_action_dim,
        delightful = True,
        return_stats = True,
        atol = 1e-4,
        rtol = 1e-4
    )

def test_mps_welford_shifted_stability_vs_fp64():
    torch.manual_seed(7)
    dev = 'mps'
    b, t = 128, 83
    lp = torch.randn(b, t, device = dev) * 0.4
    old_lp = torch.randn(b, t, device = dev) * 0.4
    adv = torch.randn(b, t, device = dev) * 0.5 + 1e4
    mask = torch.rand(b, t, device = dev) > 0.2

    _, stats = ppo_actor_loss(
        lp, old_lp, adv,
        mask = mask, normalize_advantages = True, return_stats = True, use_fused_kernel = True
    )
    valid64 = adv.cpu().double()[mask.cpu()]
    mean64 = valid64.mean().item()
    var64 = ((valid64 - mean64) ** 2).mean().item()

    assert abs(stats.mean.item() - mean64) < 5e-4
    assert abs(stats.var.item() - var64) < 5e-5

# 3. Action-dim modes (sum vs per_action_dim) including large A

@param('loss_fn', (ppo_actor_loss, spo_actor_loss, hpo_actor_loss))
@param('per_action_dim', (False, True))
@param('action_dim', (1, 5, 19))
@param('use_mask', (False, True))
@param('delightful', (False, True))
def test_mps_action_dims(loss_fn, per_action_dim, action_dim, use_mask, delightful):
    torch.manual_seed(3)
    dev = 'mps'
    lp = torch.randn(8, 13, action_dim, device = dev) * 0.5
    old_lp = torch.randn(8, 13, action_dim, device = dev) * 0.5
    adv = torch.randn(8, 13, device = dev)
    mask = (torch.rand(8, 13, device = dev) > 0.2) if use_mask else None

    assert_loss_and_grads_close(
        loss_fn, lp, old_lp, adv,
        mask = mask,
        per_action_dim = per_action_dim,
        delightful = delightful,
        normalize_advantages = True
    )

# 4. Sequence-wise (GSPO) across all advantage layouts, action dims, masks, and padding invariance

@param('loss_fn', (ppo_actor_loss, spo_actor_loss, partial(spo_actor_loss, asymmetric = True), hpo_actor_loss))
@param('per_action_dim', (False, True))
@param('adv_kind', ('per_seq', 'per_token'))
@param('delightful', (False, True))
@param('use_mask', (False, True))
def test_mps_sequence_wise_parity(loss_fn, per_action_dim, adv_kind, delightful, use_mask):
    torch.manual_seed(4)
    dev = 'mps'
    b, t, a = 12, 41, 4
    shape = (b, t, a) if per_action_dim else (b, t)
    lp = torch.randn(*shape, device = dev) * 0.5
    old_lp = torch.randn(*shape, device = dev) * 0.5
    adv = torch.randn(b, device = dev) if adv_kind == 'per_seq' else torch.randn(b, t, device = dev)
    mask = None
    if use_mask:
        mask = torch.rand(b, t, device = dev) > 0.3
        mask[0] = False  # all-False trajectory edge case

    assert_loss_and_grads_close(
        loss_fn, lp, old_lp, adv,
        mask = mask,
        normalize_advantages = True,
        delightful = delightful,
        per_action_dim = per_action_dim,
        sequence_wise = True,
        return_stats = True,
        atol = 5e-5,
        rtol = 5e-5
    )

@param('loss_fn', (ppo_actor_loss, spo_actor_loss, hpo_actor_loss))
def test_mps_sequence_wise_action_sum_and_1d_and_padding(loss_fn):
    torch.manual_seed(5)
    dev = 'mps'

    # 3D with per_action_dim=False (sums across A then averages across T)
    lp = torch.randn(6, 19, 5, device = dev) * 0.3
    old_lp = torch.randn(6, 19, 5, device = dev) * 0.3
    adv = torch.randn(6, device = dev)
    mask = torch.rand(6, 19, device = dev) > 0.25
    assert_loss_and_grads_close(loss_fn, lp, old_lp, adv, mask = mask, per_action_dim = False, sequence_wise = True)

    # 1D single trajectory
    lp_1d = torch.randn(23, device = dev) * 0.4
    old_1d = torch.randn(23, device = dev) * 0.4
    adv_1d = torch.randn(23, device = dev)
    mask_1d = torch.rand(23, device = dev) > 0.3
    assert_loss_and_grads_close(
        loss_fn, lp_1d, old_1d, adv_1d,
        mask = mask_1d,
        min_advantage_std = None,
        sequence_wise = True
    )

    # Padding invariance with huge garbage values in masked-out slots
    lp_pad = torch.randn(4, 16, device = dev) * 0.4
    old_pad = torch.randn(4, 16, device = dev) * 0.4
    adv_pad = torch.randn(4, device = dev)
    m_pad = torch.tensor([
        [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ], device = dev, dtype = torch.bool)

    loss_clean = loss_fn(lp_pad, old_pad, adv_pad, mask = m_pad, sequence_wise = True, use_fused_kernel = True)
    lp_dirty = lp_pad.clone().masked_fill_(~m_pad, 1e3).requires_grad_(True)
    old_dirty = old_pad.clone().masked_fill_(~m_pad, -1e3)
    loss_dirty = loss_fn(lp_dirty, old_dirty, adv_pad, mask = m_pad, sequence_wise = True, use_fused_kernel = True)
    loss_dirty.backward()

    assert torch.allclose(loss_clean, loss_dirty, atol = 1e-5)
    assert torch.isfinite(lp_dirty.grad).all()
    assert (lp_dirty.grad[~m_pad] == 0.).all()

# 5. Multi-critic grouped advantages & grouped_actor_loss

@param('loss_fn', (ppo_actor_loss, spo_actor_loss, hpo_actor_loss))
@param('group_dim', (-2, -1))
def test_mps_grouped_and_multi_critic(loss_fn, group_dim):
    torch.manual_seed(6)
    dev = 'mps'
    b, g, t = 8, 4, 29
    shape = (b, g, t) if group_dim == -2 else (b, t, g)
    scales = torch.tensor([0.05, 1., 10., 100.], device = dev)
    scales = scales[None, :, None] if group_dim == -2 else scales[None, None, :]

    lp = torch.randn(*shape, device = dev) * 0.5
    old_lp = torch.randn(*shape, device = dev) * 0.5
    adv = torch.randn(*shape, device = dev) * scales
    mask = torch.rand(b, t, device = dev) > 0.2

    assert_loss_and_grads_close(
        loss_fn, lp, old_lp, adv,
        mask = mask,
        group_dim = group_dim,
        normalize_advantages = True,
        return_stats = True
    )
    assert_loss_and_grads_close(
        loss_fn, lp, old_lp, adv,
        mask = None,
        group_dim = group_dim,
        normalize_advantages = True,
        return_stats = True
    )

    # grouped_actor_loss hybrid partition on MPS
    lp_flat = torch.randn(b, t, device = dev, requires_grad = True)
    lp_flat_ref = lp_flat.detach().clone().requires_grad_(True)
    old_flat = torch.randn(b, t, device = dev)
    adv_g = torch.randn(b, g, t, device = dev) * torch.tensor([0.1, 1., 10., 50.], device = dev)[None, :, None]

    out_f = grouped_actor_loss(
        lp_flat, old_flat, adv_g,
        actor_loss_fn = loss_fn, combine = ((0, 1), 2, 3),
        group_dim = 1, mask = mask, use_fused_kernel = True
    )
    out_r = grouped_actor_loss(
        lp_flat_ref, old_flat, adv_g,
        actor_loss_fn = loss_fn, combine = ((0, 1), 2, 3),
        group_dim = 1, mask = mask, use_fused_kernel = False
    )
    out_f.backward()
    out_r.backward()
    assert torch.allclose(out_f, out_r, atol = 5e-5, rtol = 5e-5)
    assert torch.allclose(lp_flat.grad, lp_flat_ref.grad, atol = 5e-5, rtol = 5e-5)

# 6. Exact boundary / tie gradients, skip_update (min_advantage_std), all-False masks, overflow guards, fp16/bf16, non-contiguous

def test_mps_exact_boundaries_and_edge_cases():
    dev = 'mps'

    # Exact PPO boundaries: r == hi, r == lo, r == dual_clip, adv == 0, lr == clamp
    lp = torch.tensor([math.log(1.2), math.log(0.8), math.log(3.0), 0.5, 2.0, -2.0], device = dev)
    old_lp = torch.zeros_like(lp)
    adv = torch.tensor([1.0, -1.0, -1.0, 0.0, 1.0, -1.0], device = dev)
    assert_loss_and_grads_close(ppo_actor_loss, lp, old_lp, adv, eps_clip = 0.2, dual_clip = True, log_ratio_clamp = (-2.0, 2.0))

    # Exact SPO boundaries: r == 1, adv == 0, asymmetric
    lp_s = torch.tensor([0.0, 0.5, math.log(1.3), -0.4], device = dev)
    old_s = torch.zeros_like(lp_s)
    adv_s = torch.tensor([1.0, 0.0, 1.5, -2.0], device = dev)
    assert_loss_and_grads_close(spo_actor_loss, lp_s, old_s, adv_s, eps_clip = (0.2, 0.3), asymmetric = True, dual_clip = True)

    # Exact HPO boundaries + straight-through clamp + value errors
    lp_h = torch.tensor([0.05, 0.25, 0.45, 5.0, -5.0, 0.1], device = dev)
    old_h = torch.zeros_like(lp_h)
    adv_h = torch.tensor([1.0, 1.0, 1.0, 1.0, -1.0, 0.0], device = dev)
    assert_loss_and_grads_close(hpo_actor_loss, lp_h, old_h, adv_h, eps_clip = 0.2, target_scale = 1.25, log_ratio_clamp = (-1.0, 1.0))

    with pytest.raises(ValueError):
        hpo_actor_loss(torch.zeros(2, device = dev), torch.zeros(2, device = dev), torch.ones(2, device = dev), target_scale = 0.5)
    with pytest.raises(ValueError):
        hpo_actor_loss(torch.zeros(2, device = dev), torch.zeros(2, device = dev), torch.ones(2, device = dev), log_ratio_clamp = (-0.2, 0.2))

    # Zero-variance advantages -> skip_update zeros loss AND grads with zero CPU-GPU sync
    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        lp_z = torch.randn(4, 8, device = dev, requires_grad = True)
        old_z = torch.randn(4, 8, device = dev)
        adv_z = torch.full((4, 8), 3.5, device = dev)
        for m in (None, torch.ones(4, 8, device = dev, dtype = torch.bool)):
            lp_z.grad = None
            loss, stats = fn(lp_z, old_z, adv_z, mask = m, min_advantage_std = 1e-3, return_stats = True, use_fused_kernel = True)
            assert torch.all(loss == 0.)
            assert torch.allclose(stats.var, torch.zeros(1, 1, device = dev), atol = 1e-6)
            loss.sum().backward()
            assert torch.all(lp_z.grad == 0.)

    # All-False mask -> 0 loss, 0 grad, finite stats
    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        lp_m = torch.randn(4, 8, device = dev, requires_grad = True)
        old_m = torch.randn(4, 8, device = dev)
        adv_m = torch.randn(4, 8, device = dev)
        zero_mask = torch.zeros(4, 8, device = dev, dtype = torch.bool)
        loss, stats = fn(lp_m, old_m, adv_m, mask = zero_mask, normalize_advantages = True, return_stats = True, use_fused_kernel = True)
        loss.backward()
        assert torch.isfinite(loss) and loss.item() == 0.
        assert torch.isfinite(lp_m.grad).all() and (lp_m.grad == 0.).all()
        assert stats.mean.item() == 0. and stats.var.item() == 0.

    # Overflow guard with log_ratio_clamp
    for fn in (ppo_actor_loss, spo_actor_loss):
        lp_big = torch.tensor([200., -200.], device = dev, requires_grad = True)
        loss = fn(lp_big, torch.zeros(2, device = dev), torch.tensor([-1., 1.], device = dev), log_ratio_clamp = (-20., 20.), use_fused_kernel = True)
        assert torch.isfinite(loss).all()
        loss.sum().backward()
        assert torch.isfinite(lp_big.grad).all()

    # Non-contiguous views & fp16/bf16 force_fp32
    base = torch.randn(8, 16, device = dev)
    lp_nc = base[:, ::2].detach().clone().requires_grad_(True)
    old_nc = base[:, 1::2]
    adv_nc = torch.randn(8, 16, device = dev)[:, ::2]
    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        assert_loss_and_grads_close(fn, lp_nc, old_nc, adv_nc, mask = torch.ones(8, 8, device = dev, dtype = torch.bool))

        for dt in (torch.float16, torch.bfloat16):
            lp_low = torch.randn(4, 8, device = dev, dtype = dt, requires_grad = True)
            out = fn(lp_low, torch.randn(4, 8, device = dev, dtype = dt), torch.randn(4, 8, device = dev, dtype = dt), use_fused_kernel = True)
            assert out.dtype == torch.float32
            out.sum().backward()
            assert lp_low.grad.dtype == dt and torch.isfinite(lp_low.grad).all()

    # Direct kernel API smoke check
    lp_d = torch.randn(4, 8, device = dev, requires_grad = True)
    old_d = torch.randn(4, 8, device = dev)
    adv_d = torch.randn(4, 8, device = dev)
    for kfn, rfn in (
        (mps_ppo_actor_loss, ppo_actor_loss),
        (mps_spo_actor_loss, spo_actor_loss),
        (mps_hpo_actor_loss, hpo_actor_loss),
    ):
        y_k = kfn(lp_d, old_d, adv_d)
        y_r = rfn(lp_d, old_d, adv_d, use_fused_kernel = False)
        assert torch.allclose(y_k, y_r, atol = 1e-5)

    # Differentiating through z_score(advantages) gracefully falls back and matches eager
    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        lp_g = torch.randn(4, 8, device = dev, requires_grad = True)
        adv_g = torch.randn(4, 8, device = dev, requires_grad = True)
        lp_gr = lp_g.detach().clone().requires_grad_(True)
        adv_gr = adv_g.detach().clone().requires_grad_(True)
        old_g = torch.randn(4, 8, device = dev)

        fn(lp_g, old_g, adv_g, normalize_advantages = True, use_fused_kernel = True).sum().backward()
        fn(lp_gr, old_g, adv_gr, normalize_advantages = True, use_fused_kernel = False).sum().backward()
        assert torch.allclose(lp_g.grad, lp_gr.grad, atol = 1e-5)
        assert torch.allclose(adv_g.grad, adv_gr.grad, atol = 1e-5)

# 7. Adversarial stress tests (inference_mode poisoning, grid boundaries, 0-D, 4D grouped+action, large A/T, extreme delight)

def test_mps_inference_mode_then_grad_safety():
    from x_ppo.kernels.common import dummy_buf

    dev = 'mps'
    dummy_buf.cache_clear()

    lp = torch.randn(4, 16, device = dev)
    old_lp = torch.randn(4, 16, device = dev)
    adv = torch.randn(4, 16, device = dev)
    mask = torch.rand(4, 16, device = dev) > 0.2

    # First-ever calls happen inside inference_mode
    with torch.inference_mode():
        for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
            y1 = fn(lp, old_lp, adv, mask = mask, use_fused_kernel = True)
            y2, st = fn(lp, old_lp, adv, mask = mask, sequence_wise = True, return_stats = True, use_fused_kernel = True)
            assert torch.isfinite(y1) and torch.isfinite(y2) and torch.isfinite(st.mean)

    # Subsequent autograd backward must succeed cleanly without inference-tensor poisoning
    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        for seq in (False, True):
            lp_t = lp.clone().requires_grad_(True)
            loss = fn(lp_t, old_lp, adv, mask = mask, sequence_wise = seq, use_fused_kernel = True)
            loss.backward()
            assert lp_t.grad is not None and torch.isfinite(lp_t.grad).all()

@param('n', (1, 2, 31, 32, 33, 128, 129, 256, 1024, 1025, 4097))
def test_mps_grid_boundary_sizes(n):
    torch.manual_seed(n)
    dev = 'mps'
    lp = torch.randn(n, device = dev) * 0.4
    old_lp = torch.randn(n, device = dev) * 0.4
    adv = torch.randn(n, device = dev) * 2.0 + 1.0
    mask = torch.rand(n, device = dev) > 0.2
    if not mask.any():
        mask[0] = True

    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        assert_loss_and_grads_close(
            fn, lp, old_lp, adv,
            mask = mask,
            normalize_advantages = True,
            min_advantage_std = 1e-6 if n > 1 else None,
            return_stats = True,
            atol = 1e-4,
            rtol = 1e-4
        )

def test_mps_adversarial_edge_cases():
    torch.manual_seed(99)
    dev = 'mps'

    # 0-D scalar tensors
    lp0 = torch.tensor(0.3, device = dev)
    old0 = torch.tensor(0.1, device = dev)
    adv0 = torch.tensor(1.5, device = dev)
    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        for m in (None, torch.tensor(True, device = dev), torch.tensor(False, device = dev)):
            assert_loss_and_grads_close(fn, lp0, old0, adv0, mask = m, min_advantage_std = None, return_stats = True)

    # 4D grouped + action_dim (group_dim = 1 and group_dim = 0)
    lp4 = torch.randn(2, 3, 7, 5, device = dev) * 0.3
    old4 = torch.randn(2, 3, 7, 5, device = dev) * 0.3
    adv4 = torch.randn(2, 3, 7, device = dev)
    m4 = torch.rand(2, 7, device = dev) > 0.2
    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        for per_a in (False, True):
            assert_loss_and_grads_close(
                fn, lp4, old4, adv4,
                mask = m4, group_dim = 1, per_action_dim = per_a,
                normalize_advantages = True, return_stats = True
            )

    # Large action_dim (100 > 64)
    lp_la = torch.randn(6, 11, 100, device = dev) * 0.1
    old_la = torch.randn(6, 11, 100, device = dev) * 0.1
    adv_la = torch.randn(6, 11, device = dev)
    m_la = torch.rand(6, 11, device = dev) > 0.2
    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        for per_a in (False, True):
            for m in (None, m_la):
                assert_loss_and_grads_close(fn, lp_la, old_la, adv_la, mask = m, per_action_dim = per_a, atol = 1e-4, rtol = 1e-4)

    # Long sequence_wise (T = 1500), continuous float mask, all-False mask, and per-action-dim adv
    lp_lt = torch.randn(4, 1500, device = dev) * 0.4
    old_lt = torch.randn(4, 1500, device = dev) * 0.4
    adv_lt = torch.randn(4, 1500, device = dev)
    m_float = torch.rand(4, 1500, device = dev) * (torch.rand(4, 1500, device = dev) > 0.2).float()
    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        assert_loss_and_grads_close(fn, lp_lt, old_lt, adv_lt, mask = m_float, sequence_wise = True, normalize_advantages = True, atol = 1e-4, rtol = 1e-4)

        # all-False mask in sequence_wise
        lp_z = torch.randn(3, 8, device = dev, requires_grad = True)
        loss_z = fn(lp_z, torch.randn(3, 8, device = dev), torch.randn(3, 8, device = dev), mask = torch.zeros(3, 8, device = dev, dtype = torch.bool), sequence_wise = True, normalize_advantages = True)
        loss_z.backward()
        assert loss_z.item() == 0. and (lp_z.grad == 0.).all()

        # per-action-dim adv in sequence_wise: (B, T, A) with mask=None, plus (B, T) and (B,) with mask
        lp_pa = torch.randn(4, 9, 3, device = dev) * 0.4
        old_pa = torch.randn(4, 9, 3, device = dev) * 0.4
        m_pa = torch.rand(4, 9, device = dev) > 0.25
        assert_loss_and_grads_close(fn, lp_pa, old_pa, torch.randn(4, 9, 3, device = dev), mask = None, per_action_dim = True, sequence_wise = True, normalize_advantages = True, atol = 5e-5, rtol = 5e-5)
        for adv_pa in (torch.randn(4, 9, device = dev), torch.randn(4, device = dev)):
            assert_loss_and_grads_close(fn, lp_pa, old_pa, adv_pa, mask = m_pa, per_action_dim = True, sequence_wise = True, normalize_advantages = True, atol = 5e-5, rtol = 5e-5)

        # action_dim == 1 in both standard and sequence_wise modes
        lp_a1 = torch.randn(4, 7, 1, device = dev) * 0.4
        old_a1 = torch.randn(4, 7, 1, device = dev) * 0.4
        adv_a1 = torch.randn(4, 7, device = dev)
        m_a1 = torch.rand(4, 7, device = dev) > 0.2
        for per_a in (False, True):
            for seq in (False, True):
                assert_loss_and_grads_close(fn, lp_a1, old_a1, adv_a1, mask = m_a1, per_action_dim = per_a, sequence_wise = seq, normalize_advantages = True)

        # 1D sequence_wise with 0-D scalar advantage and broadcast mask
        assert_loss_and_grads_close(fn, torch.randn(12, device = dev) * 0.4, torch.randn(12, device = dev) * 0.4, torch.tensor(1.2, device = dev), mask = torch.rand(12, device = dev) > 0.2, sequence_wise = True, min_advantage_std = None, return_stats = True)
        m_1d = torch.tensor([True, True, False, True], device = dev)
        assert_loss_and_grads_close(fn, torch.randn(4, 6, device = dev) * 0.4, torch.randn(4, 6, device = dev) * 0.4, torch.randn(4, device = dev), mask = m_1d, sequence_wise = True, normalize_advantages = True)
        assert_loss_and_grads_close(fn, torch.randn(4, 6, device = dev) * 0.4, torch.randn(4, 6, device = dev) * 0.4, torch.randn(4, 6, device = dev), mask = m_1d[:, None], normalize_advantages = True)

    # Broadcast advantages with normalize_advantages (graceful fallback parity)
    lp_bc = torch.randn(2, 3, 4, device = dev) * 0.4
    old_bc = torch.randn(2, 3, 4, device = dev) * 0.4
    adv_bc = torch.randn(2, 1, 4, device = dev)
    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        assert_loss_and_grads_close(fn, lp_bc, old_bc, adv_bc, group_dim = -2, normalize_advantages = True, return_stats = True)

    # Extreme delightful temp (|z| > 1000) -> overflow-safe sigmoid, finite grads
    lp_ex = torch.randn(8, 16, device = dev) * 5.0
    old_ex = torch.randn(8, 16, device = dev) * 5.0
    adv_ex = torch.randn(8, 16, device = dev) * 10.0
    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        assert_loss_and_grads_close(fn, lp_ex, old_ex, adv_ex, delightful = True, delight_temp = 1e-3, log_ratio_clamp = (-10., 10.), atol = 5e-4, rtol = 5e-4)

    # Standard & sequence_wise padding invariance with NaN/Inf in masked-out slots
    m_std = torch.tensor([[True, True, False, False], [True, False, True, False]], device = dev)
    lp_clean = torch.randn(2, 4, device = dev) * 0.4
    old_clean = torch.randn(2, 4, device = dev) * 0.4
    adv_clean = torch.randn(2, 4, device = dev)
    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        for seq in (False, True):
            y_clean = fn(lp_clean, old_clean, adv_clean, mask = m_std, normalize_advantages = True, sequence_wise = seq, use_fused_kernel = True)
            lp_d = lp_clean.clone().masked_fill_(~m_std, float('nan')).requires_grad_(True)
            old_d = old_clean.clone().masked_fill_(~m_std, float('inf'))
            adv_d = adv_clean.clone().masked_fill_(~m_std, float('nan'))
            y_dirty = fn(lp_d, old_d, adv_d, mask = m_std, normalize_advantages = True, sequence_wise = seq, use_fused_kernel = True)
            y_dirty.backward()
            assert torch.allclose(y_clean, y_dirty, atol = 1e-5)
            assert torch.isfinite(lp_d.grad).all() and (lp_d.grad[~m_std] == 0.).all()

    # min_advantage_std = 0.0 and PPO eps_clip = 0.0
    lp_e = torch.randn(4, 8, device = dev) * 0.4
    old_e = torch.randn(4, 8, device = dev) * 0.4
    assert_loss_and_grads_close(ppo_actor_loss, lp_e, old_e, torch.randn(4, 8, device = dev), eps_clip = 0.0, min_advantage_std = 0.0)
    z_loss = ppo_actor_loss(lp_e, old_e, torch.ones(4, 8, device = dev), min_advantage_std = 0.0, use_fused_kernel = True)
    assert torch.all(z_loss == 0.)

    # retain_graph=True double backward + once_differentiable guard on create_graph=True + non-contiguous grad_out
    adv_rg = torch.randn(4, 8, device = dev)
    m_rg = torch.rand(4, 8, device = dev) > 0.2
    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        for seq in (False, True):
            lp_rg = lp_e.clone().requires_grad_(True)
            loss_rg = fn(lp_rg, old_e, adv_rg, mask = m_rg, sequence_wise = seq, use_fused_kernel = True)
            g1 = torch.autograd.grad(loss_rg, lp_rg, retain_graph = True)[0]
            g2 = torch.autograd.grad(loss_rg, lp_rg)[0]
            assert torch.equal(g1, g2)

            lp_cg = lp_e.clone().requires_grad_(True)
            loss_cg = fn(lp_cg, old_e, adv_rg, mask = m_rg, sequence_wise = seq, use_fused_kernel = True)
            with pytest.raises(RuntimeError):
                g_cg = torch.autograd.grad(loss_cg, lp_cg, create_graph = True)[0]
                g_cg.sum().backward()

        # Non-contiguous grad_out on unreduced loss
        lp_nc_f = lp_e.clone().requires_grad_(True)
        lp_nc_r = lp_e.clone().requires_grad_(True)
        go_nc = torch.randn(8, 4, device = dev).T
        assert not go_nc.is_contiguous()
        fn(lp_nc_f, old_e, adv_rg, use_fused_kernel = True).backward(go_nc)
        fn(lp_nc_r, old_e, adv_rg, use_fused_kernel = False).backward(go_nc)
        assert torch.allclose(lp_nc_f.grad, lp_nc_r.grad, atol = 5e-5, rtol = 5e-5)

    # Direct kernel call under autocast stays fp32
    with torch.autocast(device_type = 'mps', dtype = torch.float16):
        y_ac = mps_ppo_actor_loss(lp_e.half(), old_e.half(), torch.randn(4, 8, device = dev, dtype = torch.float16), normalize_advantages = True)
        assert y_ac.dtype == torch.float32

def test_mps_finite_difference_gradcheck():
    # Central finite-difference check directly verifying analytic kernel gradients (not just eager parity)
    torch.manual_seed(1234)
    dev = 'mps'
    eps_fd = 1e-3

    cases = [
        (ppo_actor_loss, dict(eps_clip = (0.15, 0.25), dual_clip = True, log_ratio_clamp = (-2., 2.))),
        (spo_actor_loss, dict(eps_clip = (0.15, 0.25), asymmetric = False, dual_clip = True)),
        (spo_actor_loss, dict(eps_clip = (0.15, 0.25), asymmetric = True, dual_clip = True)),
        (hpo_actor_loss, dict(eps_clip = (0.15, 0.25), target_scale = (1.2, 1.4), min_advantage_std = None)),
        (ppo_actor_loss, dict(eps_clip = 0.2, per_action_dim = True, sequence_wise = True)),
        (hpo_actor_loss, dict(eps_clip = 0.2, target_scale = 1.25, per_action_dim = True, sequence_wise = True, min_advantage_std = None)),
        # delightful detaches gate(lp, adv) so FD wrt old_lp still matches analytic grad exactly
        (ppo_actor_loss, dict(eps_clip = 0.2, delightful = True, delight_temp = 0.7)),
    ]

    for fn, kw in cases:
        is_pa = kw.get('per_action_dim', False)
        is_delight = kw.get('delightful', False)
        shape = (3, 4, 2) if is_pa else (3, 4)
        lp = torch.randn(*shape, device = dev) * 0.25
        old_lp = torch.randn(*shape, device = dev) * 0.25
        adv = torch.randn(3, 4, device = dev)
        adv = torch.where(adv.abs() < 0.2, adv.sign().clamp(min = -1.) + 0.5, adv)
        mask = torch.tensor([[True, True, True, False], [True, False, True, True], [True, True, False, False]], device = dev)

        lp_g = lp.clone().requires_grad_(True)
        old_g = old_lp.clone().requires_grad_(True)
        adv_g = adv.clone().requires_grad_(True)
        loss = fn(lp_g, old_g, adv_g, mask = mask, use_fused_kernel = True, **kw)
        loss.backward()

        targets = (('old_lp', old_lp, old_g.grad),) if is_delight else (('lp', lp, lp_g.grad), ('old_lp', old_lp, old_g.grad))
        for name, base, analytic in targets:
            flat_base = base.reshape(-1)
            fd = torch.zeros_like(flat_base)
            for idx in range(flat_base.numel()):
                p = flat_base.clone(); p[idx] += eps_fd
                m = flat_base.clone(); m[idx] -= eps_fd
                if name == 'lp':
                    yp = fn(p.reshape(shape), old_lp, adv, mask = mask, use_fused_kernel = True, **kw).item()
                    ym = fn(m.reshape(shape), old_lp, adv, mask = mask, use_fused_kernel = True, **kw).item()
                else:
                    yp = fn(lp, p.reshape(shape), adv, mask = mask, use_fused_kernel = True, **kw).item()
                    ym = fn(lp, m.reshape(shape), adv, mask = mask, use_fused_kernel = True, **kw).item()
                fd[idx] = (yp - ym) / (2. * eps_fd)
            assert torch.allclose(analytic.reshape(-1), fd, atol = 2e-3, rtol = 2e-2), f'FD mismatch {fn.__name__} {kw} {name}: max={(analytic.reshape(-1)-fd).abs().max().item()}'

        if not is_delight:
            flat_adv = adv.reshape(-1)
            fd_a = torch.zeros_like(flat_adv)
            for idx in range(flat_adv.numel()):
                p = flat_adv.clone(); p[idx] += eps_fd
                m = flat_adv.clone(); m[idx] -= eps_fd
                yp = fn(lp, old_lp, p.reshape(3, 4), mask = mask, use_fused_kernel = True, **kw).item()
                ym = fn(lp, old_lp, m.reshape(3, 4), mask = mask, use_fused_kernel = True, **kw).item()
                fd_a[idx] = (yp - ym) / (2. * eps_fd)
            assert torch.allclose(adv_g.grad.reshape(-1), fd_a, atol = 2e-3, rtol = 2e-2), f'FD adv mismatch {fn.__name__} {kw}'

def test_mps_auto_detect_default_and_disable_toggle(monkeypatch):
    from x_ppo.kernels import mps as mps_mod

    assert is_fused_kernel_available()

    calls = 0
    orig_actor_fwd = mps_mod._mps_actor_loss_fwd

    def spy_fwd(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_actor_fwd(*args, **kwargs)

    monkeypatch.setattr(mps_mod, '_mps_actor_loss_fwd', spy_fwd)
    monkeypatch.setattr(mps_mod, 'MPS_BACKEND', mps_mod.MPS_BACKEND._replace(actor_loss_fwd = spy_fwd))
    # rebuild dispatch closures bound to patched backend
    patched = mps_mod.make_actor_losses(mps_mod.MPS_BACKEND, 'mps')
    monkeypatch.setattr(mps_mod, 'ppo_actor_loss', patched[0])
    monkeypatch.setattr(mps_mod, 'spo_actor_loss', patched[1])
    monkeypatch.setattr(mps_mod, 'hpo_actor_loss', patched[2])

    dev = 'mps'
    lp = torch.randn(8, 16, device = dev, requires_grad = True)
    old_lp = torch.randn(8, 16, device = dev)
    adv = torch.randn(8, 16, device = dev)

    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        calls = 0
        fn(lp, old_lp, adv).mean().backward()
        assert calls == 1, f'{fn.__name__} with default use_fused_kernel=None should auto-dispatch MPS'

        calls = 0
        fn(lp, old_lp, adv, use_fused_kernel = False).mean().backward()
        assert calls == 0, f'{fn.__name__} with use_fused_kernel=False must bypass MPS'


