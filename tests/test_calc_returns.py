import pytest
import torch

from x_ppo.values import calc_returns

def test_truncated_bootstraps_terminated_does_not():
    rewards, next_value = torch.ones(1, 1), torch.tensor([10.])
    truncated = calc_returns(rewards, gamma = 0.5, next_value = next_value, truncated = torch.tensor([[True]]))
    assert torch.allclose(truncated, torch.tensor([[6.]]))
    terminated = calc_returns(rewards, gamma = 0.5, next_value = next_value, terminated = torch.tensor([[True]]))
    assert torch.allclose(terminated, torch.tensor([[1.]]))

def test_recurrence_cut_at_episode_ends():
    gamma = 0.5
    rewards = torch.tensor([[1., 2., 3., 4.]])
    terminated = torch.tensor([[False, True, False, False]])
    truncated = torch.tensor([[False, False, False, True]])
    returns = calc_returns(rewards, gamma = gamma, terminated = terminated, truncated = truncated)
    assert torch.allclose(returns, torch.tensor([[2., 2., 5., 4.]]))
    changed = rewards.clone()
    changed[0, 2:] += 100.
    changed_returns = calc_returns(changed, gamma = gamma, terminated = terminated, truncated = truncated)
    assert torch.allclose(changed_returns[0, :2], returns[0, :2])

def test_lens_bootstrap_on_last_valid_timestep():
    rewards, lens, next_value = torch.zeros(1, 5), torch.tensor([3]), torch.tensor([8.])
    truncated = torch.zeros(1, 5, dtype = torch.bool)
    truncated[0, 2] = True
    returns = calc_returns(rewards, gamma = 0.5, next_value = next_value, lens = lens, truncated = truncated)
    assert torch.allclose(returns[0, :3], torch.tensor([1., 2., 4.]))
    assert torch.allclose(returns[0, 3:], torch.zeros(2))
    terminated = torch.zeros(1, 5, dtype = torch.bool)
    terminated[0, 2] = True
    returns = calc_returns(rewards, gamma = 0.5, next_value = next_value, lens = lens, terminated = terminated)
    assert torch.allclose(returns[0, :3], torch.zeros(3))

def test_gymnasium_signals_reject_masks():
    with pytest.raises(ValueError):
        calc_returns(torch.ones(1, 2), masks = torch.ones(1, 2), terminated = torch.zeros(1, 2, dtype = torch.bool))

def test_masks_path_unchanged():
    rewards, masks = torch.tensor([[1., 2., 3.]]), torch.tensor([[1., 0., 1.]])
    returns = calc_returns(rewards, masks = masks, gamma = 0.5, next_value = torch.tensor([10.]))
    assert torch.allclose(returns, torch.tensor([[2., 2., 8.]]))
