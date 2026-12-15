import pytest
import torch
from torch import einsum
from torch_einops_utils import z_score, masked_mean, lens_to_mask

from x_ppo import (
    ppo_actor_loss,
    spo_actor_loss,
    hpo_actor_loss,
    grouped_actor_loss,
    calc_gae,
    calc_returns,
    combine_grouped_advantages,
    clipped_value_loss_fn,
    improved_value_clipping_fn
)

param = pytest.mark.parametrize

def exists(val):
    return val is not None

# multi-critic - grouped advantages from separate value networks

@param('reduce, reference', (
    ('mean', lambda t: t.mean(dim = 1)),
    ('sum', lambda t: t.sum(dim = 1)),
    ('max', lambda t: t.amax(dim = 1)),
    ('min', lambda t: t.amin(dim = 1))
))
def test_combine_grouped_advantages_reduce_modes(reduce, reference):
    b, g, n = 2, 4, 6
    advantages = torch.randn(b, g, n)

    combined = combine_grouped_advantages(advantages, normalize = False, group_dim = 1, reduce = reduce)

    assert torch.allclose(combined, reference(advantages))

def test_combine_grouped_advantages_weights_and_callable():
    advantages = torch.randn(2, 4, 6)
    weights = torch.tensor([0.5, 0.3, 0.2, 1.0])
    expected = einsum('b g n, g -> b n', advantages, weights)

    weighted_sum = combine_grouped_advantages(advantages, weights = weights, normalize = False, group_dim = 1, reduce = 'sum')
    assert torch.allclose(weighted_sum, expected)

    # for 'mean' the weights act as importance and are renormalized

    weighted_mean = combine_grouped_advantages(advantages, weights = weights, normalize = False, group_dim = 1)
    assert torch.allclose(weighted_mean, expected / weights.sum())

    # custom combination rules receive the group first layout

    reduce_fn = lambda grouped: grouped[0] - grouped[1:].mean(dim = 0)
    combined = combine_grouped_advantages(advantages, normalize = False, group_dim = 1, reduce = reduce_fn)
    assert torch.allclose(combined, reduce_fn(advantages.movedim(1, 0)))

    with pytest.raises(ValueError):
        combine_grouped_advantages(advantages, group_dim = 1, reduce = 'median')

def test_combine_grouped_advantages_normalization():
    b, g, n = 2, 3, 6

    # each group on a wildly different reward scale

    advantages = torch.randn(b, g, n) * torch.tensor([1., 5., 25.])[None, :, None]
    mask = lens_to_mask(torch.tensor([4, 6]), n)

    combined = combine_grouped_advantages(advantages, group_dim = 1, mask = mask)

    normed = z_score(advantages, dim = (0, 2), mask = mask[:, None])
    assert torch.allclose(combined, masked_mean(normed, mask = mask[:, None], dim = 1), atol = 1e-5)

    # weighted mean is invariant to the scale of the weights

    weights = torch.tensor([1., 2., 4.])
    assert torch.allclose(
        combine_grouped_advantages(advantages, weights = weights, normalize = False, group_dim = 1),
        combine_grouped_advantages(advantages, weights = weights * 10, normalize = False, group_dim = 1)
    )

def test_calc_gae_grouped_weights_match_manual_combine():
    b, g, n = 2, 3, 6
    rewards = torch.randn(b, g, n)
    values = torch.randn(b, g, n)
    masks = torch.ones(b, n)
    masks[:, -1] = 0.
    weights = torch.tensor([0.5, 0.3, 0.2])

    out = calc_gae(rewards, values, masks = masks, weights = weights, group_dim = 1, use_accelerated = False, return_advantages = True)
    raw = calc_gae(rewards, values, masks = masks, group_dim = 1, use_accelerated = False, return_advantages = True)

    # returns stay per group for the separate value networks

    assert out.returns.shape == raw.returns.shape == (b, g, n)

    expected = combine_grouped_advantages(raw.advantages, weights = weights, group_dim = 1, mask = masks)
    assert torch.allclose(out.advantages, expected, atol = 1e-5)

    # alternative reduction rules can be threaded through

    out_sum = calc_gae(rewards, values, masks = masks, weights = weights, group_reduce = 'sum', group_dim = 1, use_accelerated = False, return_advantages = True)
    expected_sum = combine_grouped_advantages(raw.advantages, weights = weights, group_dim = 1, mask = masks, reduce = 'sum')
    assert torch.allclose(out_sum.advantages, expected_sum, atol = 1e-5)

def test_value_clipping_losses_grouped():
    b, g, n = 2, 3, 6
    values = torch.randn(b, g, n, requires_grad = True)
    old_values = torch.randn(b, g, n)
    returns = torch.randn(b, g, n)
    lens = torch.tensor([3, 6])

    loss = clipped_value_loss_fn(values, old_values, returns, lens = lens)
    loss.backward()
    assert exists(values.grad)

    values.grad = None
    loss_adv = improved_value_clipping_fn(values, old_values, returns, lens = lens)
    loss_adv.backward()
    assert exists(values.grad)

    # a singleton group is equivalent to an ungrouped value head

    single = clipped_value_loss_fn(values[:, :1], old_values[:, :1], returns[:, :1], lens = lens)
    ungrouped = clipped_value_loss_fn(values[:, 0], old_values[:, 0], returns[:, 0], lens = lens)
    assert torch.allclose(single, ungrouped, atol = 1e-5)

    # a mask is equivalent to lens, in either layout

    mask = lens_to_mask(lens, n)

    loss_mask = clipped_value_loss_fn(values, old_values, returns, mask = mask)
    assert torch.allclose(loss_mask, loss, atol = 1e-5)

    # group trailing layout

    loss_last = clipped_value_loss_fn(values.movedim(1, -1), old_values.movedim(1, -1), returns.movedim(1, -1), lens = lens, group_dim = -1)
    assert torch.allclose(loss_last, loss, atol = 1e-5)

    loss_last_mask = clipped_value_loss_fn(values.movedim(1, -1), old_values.movedim(1, -1), returns.movedim(1, -1), mask = mask, group_dim = -1)
    assert torch.allclose(loss_last_mask, loss, atol = 1e-5)

def test_multi_critic_flow():
    b, g, n = 2, 4, 6

    # grouped rewards - e.g. task / style / regularization / post-task

    rewards = torch.randn(b, g, n)
    values = torch.randn(b, g, n)
    masks = torch.ones(b, n)
    masks[:, -1] = 0.

    gae = calc_gae(rewards, values, masks = masks, group_dim = 1, use_accelerated = False, return_advantages = True)
    assert gae.returns.shape == gae.advantages.shape == (b, g, n)

    weights = torch.tensor([1., 0.5, 0.25, 0.1])
    combined = combine_grouped_advantages(gae.advantages, weights = weights, group_dim = 1, mask = masks)
    assert combined.shape == (b, n)

    action_log_probs = torch.randn(b, n, requires_grad = True)
    old_action_log_probs = torch.randn(b, n)

    loss = ppo_actor_loss(action_log_probs, old_action_log_probs, combined, mask = masks)
    loss.backward()
    assert exists(action_log_probs.grad)

    # uncombined grouped advantages are rejected instead of silently broadcast

    with pytest.raises(ValueError):
        ppo_actor_loss(action_log_probs, old_action_log_probs, gae.advantages)

    with pytest.raises(ValueError):
        spo_actor_loss(action_log_probs, old_action_log_probs, gae.advantages)

    # per group value loss across the separate heads

    values_new = torch.randn(b, g, n, requires_grad = True)
    critic_loss = clipped_value_loss_fn(values_new, values, gae.returns, lens = torch.tensor([4, 6]))
    critic_loss.backward()
    assert exists(values_new.grad)

@param('actor_loss_fn', (ppo_actor_loss, spo_actor_loss))
@param('group_first', (False, True))
def test_actor_loss_per_group(actor_loss_fn, group_first):
    b, n, g = 2, 5, 3
    shape = (b, g, n) if group_first else (b, n, g)
    group_dim = -2 if group_first else -1

    action_log_probs = torch.randn(*shape, requires_grad = True)
    old_action_log_probs = torch.randn(*shape)
    group_advantages = torch.randn(*shape)
    mask = torch.ones(b, n)

    loss = actor_loss_fn(action_log_probs, old_action_log_probs, group_advantages, mask = mask, group_dim = group_dim)
    loss.backward()
    assert exists(action_log_probs.grad)

    # unreduced per group losses - allowing combination rules that act on losses instead of advantages

    per_group_loss = actor_loss_fn(action_log_probs, old_action_log_probs, group_advantages, group_dim = group_dim)
    assert per_group_loss.shape == shape

    weights = torch.tensor([1., 2., 3.])
    combined = combine_grouped_advantages(per_group_loss, weights = weights, normalize = False, group_dim = group_dim, reduce = 'sum')
    reduced = masked_mean(combined, mask = mask)
    assert reduced.ndim == 0

# horizon-split & multi-lane (LoNG, Yang et al. 2026)

@param('b', (2, 4))
@param('finite_time', (False, True))
def test_calc_gae_and_returns_per_group_horizons(b, finite_time):
    # b = 2 also checks the b == g edge case so per-group sequences never alias per-batch dims
    g, n = 2, 10
    rewards = torch.randn(b, g, n)
    values = torch.randn(b, g, n)
    next_values = torch.randn(b, g, n)
    term = torch.zeros(b, g, n, dtype = torch.bool)
    trunc = torch.zeros(b, g, n, dtype = torch.bool)
    term[:, 0, 5] = True
    term[:, 1, -1] = True
    trunc[:, 0, -1] = True

    gammas = (0.95, 0.997)
    lams = (0.95, 0.97)

    batched = calc_gae(
        rewards, values, next_values = next_values,
        terminated = term, truncated = trunc,
        gamma = gammas, lam = lams,
        group_dim = 1, finite_time = finite_time, use_accelerated = False, return_advantages = True
    )

    per_lane = [
        calc_gae(
            rewards[:, i], values[:, i], next_values = next_values[:, i],
            terminated = term[:, i], truncated = trunc[:, i],
            gamma = gammas[i], lam = lams[i],
            finite_time = finite_time, use_accelerated = False, return_advantages = True
        )
        for i in range(g)
    ]

    assert torch.allclose(batched.returns, torch.stack([p.returns for p in per_lane], dim = 1), atol = 1e-5)
    assert torch.allclose(batched.advantages, torch.stack([p.advantages for p in per_lane], dim = 1), atol = 1e-5)

    # calc_returns also supports grouped per-lane gamma

    ret_batched = calc_returns(rewards, terminated = term, truncated = trunc, next_values = next_values, gamma = gammas, group_dim = 1, use_accelerated = False)
    ret_per_lane = torch.stack([
        calc_returns(rewards[:, i], terminated = term[:, i], truncated = trunc[:, i], next_values = next_values[:, i], gamma = gammas[i], use_accelerated = False)
        for i in range(g)
    ], dim = 1)
    assert torch.allclose(ret_batched, ret_per_lane, atol = 1e-5)

def test_value_clipping_per_group_clip():
    b, g, n = 3, 2, 8
    values = torch.randn(b, g, n, requires_grad = True)
    old_values = torch.randn(b, g, n)
    returns = torch.randn(b, g, n)
    clips = (0.2, 5.0)

    for fn in (clipped_value_loss_fn, improved_value_clipping_fn):
        loss = fn(values, old_values, returns, clip = clips, group_dim = 1)
        expected = 0.5 * (
            fn(values[:, 0], old_values[:, 0], returns[:, 0], clip = clips[0]) +
            fn(values[:, 1], old_values[:, 1], returns[:, 1], clip = clips[1])
        )
        assert torch.allclose(loss, expected, atol = 1e-5)

def test_combine_grouped_advantages_lane_partition():
    b, g, n = 3, 4, 8
    advantages = torch.randn(b, g, n) * torch.tensor([0.1, 1., 10., 100.])[None, :, None]
    mask = lens_to_mask(torch.tensor([5, 7, 8]), n)

    partitioned = combine_grouped_advantages(
        advantages,
        weights = (0.7, 0.3, 1.0, 1.0),
        groups = ((0, 1), 2, 3),
        group_dim = 1,
        mask = mask
    )
    assert partitioned.shape == (b, 3, n)

    expected_0 = combine_grouped_advantages(advantages[:, :2], weights = (0.7, 0.3), group_dim = 1, mask = mask)
    expected_1 = combine_grouped_advantages(advantages[:, 2:3], group_dim = 1, mask = mask)
    expected_2 = combine_grouped_advantages(advantages[:, 3:4], group_dim = 1, mask = mask)
    assert torch.allclose(partitioned, torch.stack((expected_0, expected_1, expected_2), dim = 1), atol = 1e-5)

@param('actor_loss_fn', (ppo_actor_loss, spo_actor_loss, hpo_actor_loss))
def test_grouped_actor_loss_modes_and_hybrid_lanes(actor_loss_fn):
    b, g, n = 3, 4, 8
    action_log_probs = torch.randn(b, n, requires_grad = True)
    old_action_log_probs = torch.randn(b, n)
    advantages = torch.randn(b, g, n) * torch.tensor([0.1, 1., 10., 100.])[None, :, None]
    mask = lens_to_mask(torch.tensor([4, 6, 8]), n)

    # 1. combine='loss' (LoNG separate clipped surrogates per lane)

    loss_split = grouped_actor_loss(
        action_log_probs, old_action_log_probs, advantages,
        actor_loss_fn = actor_loss_fn, combine = 'loss', group_dim = 1, mask = mask,
        loss_weights = (1., 2., 3., 4.), loss_reduce = 'sum'
    )
    expected_split = sum(
        w * actor_loss_fn(action_log_probs, old_action_log_probs, advantages[:, i], mask = mask, normalize_advantages = True)
        for i, w in enumerate((1., 2., 3., 4.))
    )
    assert torch.allclose(loss_split, expected_split, atol = 1e-5)

    # 2. combine='advantage' (combine normalized advantages before clipping)

    loss_adv = grouped_actor_loss(
        action_log_probs, old_action_log_probs, advantages,
        actor_loss_fn = actor_loss_fn, combine = 'advantage', group_dim = 1, mask = mask,
        advantage_weights = (0.5, 0.5, 1., 1.)
    )
    comb_adv = combine_grouped_advantages(advantages, weights = (0.5, 0.5, 1., 1.), group_dim = 1, mask = mask)
    expected_adv = actor_loss_fn(action_log_probs, old_action_log_probs, comb_adv, mask = mask, normalize_advantages = False)
    assert torch.allclose(loss_adv, expected_adv, atol = 1e-5)

    # 3. Hybrid multi-lane partition: combine (0, 1) as advantages, keep 2 and 3 as separate losses

    loss_hybrid = grouped_actor_loss(
        action_log_probs, old_action_log_probs, advantages,
        actor_loss_fn = actor_loss_fn,
        combine = ((0, 1), 2, 3),
        group_dim = 1,
        mask = mask,
        advantage_weights = (0.7, 0.3, 1., 1.),
        loss_weights = (1., 1., 0.5),
        loss_reduce = 'sum'
    )
    adv_01 = combine_grouped_advantages(advantages[:, :2], weights = (0.7, 0.3), group_dim = 1, mask = mask)
    expected_hybrid = (
        1.0 * actor_loss_fn(action_log_probs, old_action_log_probs, adv_01, mask = mask, normalize_advantages = False) +
        1.0 * actor_loss_fn(action_log_probs, old_action_log_probs, advantages[:, 2], mask = mask, normalize_advantages = True) +
        0.5 * actor_loss_fn(action_log_probs, old_action_log_probs, advantages[:, 3], mask = mask, normalize_advantages = True)
    )
    assert torch.allclose(loss_hybrid, expected_hybrid, atol = 1e-5)

    # 4. loss_reduce='none' returns per-lane losses for custom multi-task optimizers (e.g. PCGrad)

    per_lane = grouped_actor_loss(
        action_log_probs, old_action_log_probs, advantages,
        actor_loss_fn = actor_loss_fn, combine = ((0, 1), 2, 3), group_dim = 1, mask = mask,
        loss_reduce = 'none'
    )
    assert per_lane.shape == (3,)
    loss_hybrid.backward()
    assert exists(action_log_probs.grad)

def test_grouped_actor_loss_flat_minibatch_and_per_group_zscore():
    # flat minibatch (B,) log_probs with (B, G) advantages
    B, G = 32, 2
    lp = torch.randn(B, requires_grad = True)
    old_lp = torch.randn(B)
    adv = torch.stack((torch.randn(B) * 0.05, torch.randn(B) * 50.), dim = -1)

    loss = grouped_actor_loss(lp, old_lp, adv, combine = 'loss', group_dim = -1)
    expected = 0.5 * (
        ppo_actor_loss(lp, old_lp, adv[:, 0], normalize_advantages = True) +
        ppo_actor_loss(lp, old_lp, adv[:, 1], normalize_advantages = True)
    )
    assert torch.allclose(loss, expected, atol = 1e-5)

    # direct grouped ppo_actor_loss normalizes each group independently rather than jointly
    lp_g = lp[:, None].expand(B, G).unsqueeze(0)
    old_lp_g = old_lp[:, None].expand(B, G).unsqueeze(0)
    adv_g = adv.unsqueeze(0)
    direct = ppo_actor_loss(lp_g, old_lp_g, adv_g, normalize_advantages = True, group_dim = -1)
    assert torch.allclose(direct.mean(dim = -1).squeeze(0), expected, atol = 1e-5)
