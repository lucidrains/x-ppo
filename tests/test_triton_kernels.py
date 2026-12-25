import math
from functools import partial

import pytest
import torch

from x_ppo import (
    grouped_actor_loss,
    hpo_actor_loss,
    is_triton_kernel_available,
    ppo_actor_loss,
    spo_actor_loss,
)
from x_ppo.kernels import (
    can_use_triton,
    triton_hpo_actor_loss,
    triton_ppo_actor_loss,
    triton_spo_actor_loss,
)

param = pytest.mark.parametrize

def test_triton_module_safe_without_cuda():
    # safe to query availability & guard on non-CUDA tensors
    x = torch.randn(2, 4)
    assert isinstance(is_triton_kernel_available(), bool)
    assert not can_use_triton(x)

requires_triton = pytest.mark.skipif(
    not is_triton_kernel_available(),
    reason = 'CUDA + Triton not available'
)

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

@requires_triton
@param('loss_fn', (ppo_actor_loss, spo_actor_loss, partial(spo_actor_loss, asymmetric = True)))
@param('eps_clip', (0.2, (0.15, 0.3)))
@param('dual_clip', (False, True))
@param('normalize_advantages', (False, True))
@param('delightful', (False, True))
@param('log_ratio_clamp', (None, (-2.0, 2.0)))
@param('mask_kind', ('none', 'bool', 'float'))
def test_triton_ppo_spo_parity(loss_fn, eps_clip, dual_clip, normalize_advantages, delightful, log_ratio_clamp, mask_kind):
    torch.manual_seed(0)
    dev = 'cuda'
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

@requires_triton
@param('eps_clip', (0.2, (0.15, 0.28)))
@param('target_scale', (1.25, (1.1, 1.8)))
@param('normalize_advantages', (False, True))
@param('delightful', (False, True))
@param('log_ratio_clamp', (None, (-1.5, 1.5)))
@param('mask_kind', ('none', 'bool', 'float'))
def test_triton_hpo_parity(eps_clip, target_scale, normalize_advantages, delightful, log_ratio_clamp, mask_kind):
    torch.manual_seed(1)
    dev = 'cuda'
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

@requires_triton
@param('loss_fn', (ppo_actor_loss, spo_actor_loss, hpo_actor_loss))
@param('normalize_advantages', (False, True))
@param('mask_kind', ('none', 'bool', 'float'))
@param('action_dim', (0, 6))
@param('per_action_dim', (False, True))
def test_triton_large_two_stage_reduction(loss_fn, normalize_advantages, mask_kind, action_dim, per_action_dim):
    if action_dim == 0 and per_action_dim:
        pytest.skip('redundant')

    torch.manual_seed(2)
    dev = 'cuda'
    b, t = 128, 83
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

@requires_triton
@param('loss_fn', (ppo_actor_loss, spo_actor_loss, partial(spo_actor_loss, asymmetric = True), hpo_actor_loss))
@param('per_action_dim', (False, True))
@param('adv_kind', ('per_seq', 'per_token'))
@param('delightful', (False, True))
@param('use_mask', (False, True))
def test_triton_sequence_wise_parity(loss_fn, per_action_dim, adv_kind, delightful, use_mask):
    torch.manual_seed(4)
    dev = 'cuda'
    b, t, a = 12, 41, 4
    shape = (b, t, a) if per_action_dim else (b, t)
    lp = torch.randn(*shape, device = dev) * 0.5
    old_lp = torch.randn(*shape, device = dev) * 0.5
    adv = torch.randn(b, device = dev) if adv_kind == 'per_seq' else torch.randn(b, t, device = dev)
    mask = None
    if use_mask:
        mask = torch.rand(b, t, device = dev) > 0.3
        mask[0] = False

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

@requires_triton
@param('loss_fn', (ppo_actor_loss, spo_actor_loss, hpo_actor_loss))
@param('group_dim', (-2, -1))
def test_triton_grouped_and_boundaries(loss_fn, group_dim):
    torch.manual_seed(6)
    dev = 'cuda'
    b, g, t = 8, 4, 29
    shape = (b, g, t) if group_dim == -2 else (b, t, g)
    lp = torch.randn(*shape, device = dev) * 0.5
    old_lp = torch.randn(*shape, device = dev) * 0.5
    adv = torch.randn(*shape, device = dev)
    mask = torch.rand(b, t, device = dev) > 0.2

    assert_loss_and_grads_close(
        loss_fn, lp, old_lp, adv,
        mask = mask,
        group_dim = group_dim,
        normalize_advantages = True,
        return_stats = True
    )

    lp_b = torch.tensor([math.log(1.2), math.log(0.8), 0.0, 2.0, -2.0], device = dev)
    old_b = torch.zeros_like(lp_b)
    adv_b = torch.tensor([1.0, -1.0, 0.0, 1.0, -1.0], device = dev)
    assert_loss_and_grads_close(loss_fn, lp_b, old_b, adv_b, eps_clip = 0.2, log_ratio_clamp = (-2.0, 2.0))

    lp_d = torch.randn(4, 8, device = dev, requires_grad = True)
    old_d = torch.randn(4, 8, device = dev)
    adv_d = torch.randn(4, 8, device = dev)
    for kfn, rfn in (
        (triton_ppo_actor_loss, ppo_actor_loss),
        (triton_spo_actor_loss, spo_actor_loss),
        (triton_hpo_actor_loss, hpo_actor_loss),
    ):
        y_k = kfn(lp_d, old_d, adv_d)
        y_r = rfn(lp_d, old_d, adv_d, use_fused_kernel = False)
        assert torch.allclose(y_k, y_r, atol = 1e-5)

    lp_flat = torch.randn(b, t, device = dev, requires_grad = True)
    lp_flat_ref = lp_flat.detach().clone().requires_grad_(True)
    old_flat = torch.randn(b, t, device = dev)
    adv_g = torch.randn(b, g, t, device = dev)
    out_f = grouped_actor_loss(lp_flat, old_flat, adv_g, actor_loss_fn = loss_fn, combine = ((0, 1), 2, 3), group_dim = 1, mask = mask, use_fused_kernel = True)
    out_r = grouped_actor_loss(lp_flat_ref, old_flat, adv_g, actor_loss_fn = loss_fn, combine = ((0, 1), 2, 3), group_dim = 1, mask = mask, use_fused_kernel = False)
    out_f.backward()
    out_r.backward()
    assert torch.allclose(out_f, out_r, atol = 5e-5, rtol = 5e-5)
    assert torch.allclose(lp_flat.grad, lp_flat_ref.grad, atol = 5e-5, rtol = 5e-5)

@requires_triton
def test_triton_inference_mode_large_dims_and_welford_stability():
    from x_ppo.kernels.common import dummy_buf

    dev = 'cuda'
    dummy_buf.cache_clear()

    lp = torch.randn(4, 16, device = dev)
    old_lp = torch.randn(4, 16, device = dev)
    adv = torch.randn(4, 16, device = dev)
    mask = torch.rand(4, 16, device = dev) > 0.2

    with torch.inference_mode():
        for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
            fn(lp, old_lp, adv, mask = mask, use_fused_kernel = True)
            fn(lp, old_lp, adv, mask = mask, sequence_wise = True, return_stats = True, use_fused_kernel = True)

    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        lp_t = lp.clone().requires_grad_(True)
        fn(lp_t, old_lp, adv, mask = mask, use_fused_kernel = True).backward()
        assert lp_t.grad is not None and torch.isfinite(lp_t.grad).all()

    # Large shifted-mean 2-stage Welford stability vs fp64
    b, t = 128, 83
    adv_shift = torch.randn(b, t, device = dev) * 0.5 + 1e4
    m_shift = torch.rand(b, t, device = dev) > 0.2
    _, stats = ppo_actor_loss(
        torch.randn(b, t, device = dev), torch.randn(b, t, device = dev), adv_shift,
        mask = m_shift, normalize_advantages = True, return_stats = True, use_fused_kernel = True
    )
    valid64 = adv_shift.cpu().double()[m_shift.cpu()]
    mean64 = valid64.mean().item()
    var64 = ((valid64 - mean64) ** 2).mean().item()
    assert abs(stats.mean.item() - mean64) < 5e-4
    assert abs(stats.var.item() - var64) < 5e-5

    # Large action_dim (100 > BLOCK_A=64), action_dim == 1, long sequence_wise (T = 1500), retain_graph & NaN-masked slots
    lp_la = torch.randn(6, 11, 100, device = dev) * 0.1
    old_la = torch.randn(6, 11, 100, device = dev) * 0.1
    adv_la = torch.randn(6, 11, device = dev)
    lp_a1 = torch.randn(4, 7, 1, device = dev) * 0.4
    old_a1 = torch.randn(4, 7, 1, device = dev) * 0.4
    adv_a1 = torch.randn(4, 7, device = dev)
    m_a1 = torch.rand(4, 7, device = dev) > 0.2
    for fn in (ppo_actor_loss, spo_actor_loss, hpo_actor_loss):
        for per_a in (False, True):
            assert_loss_and_grads_close(fn, lp_la, old_la, adv_la, mask = torch.rand(6, 11, device = dev) > 0.2, per_action_dim = per_a, atol = 1e-4, rtol = 1e-4)
            for seq in (False, True):
                assert_loss_and_grads_close(fn, lp_a1, old_a1, adv_a1, mask = m_a1, per_action_dim = per_a, sequence_wise = seq, normalize_advantages = True)
        assert_loss_and_grads_close(
            fn, torch.randn(4, 1500, device = dev) * 0.4, torch.randn(4, 1500, device = dev) * 0.4,
            torch.randn(4, 1500, device = dev), mask = torch.rand(4, 1500, device = dev) > 0.2,
            sequence_wise = True, normalize_advantages = True, atol = 1e-4, rtol = 1e-4
        )
        lp_rg = lp.clone().requires_grad_(True)
        loss_rg = fn(lp_rg, old_lp, adv, mask = mask, use_fused_kernel = True)
        g1 = torch.autograd.grad(loss_rg, lp_rg, retain_graph = True)[0]
        g2 = torch.autograd.grad(loss_rg, lp_rg)[0]
        assert torch.equal(g1, g2)


