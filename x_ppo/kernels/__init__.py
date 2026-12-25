from __future__ import annotations

import torch
from torch import Tensor

from x_ppo.kernels import mps as mps_kernels
from x_ppo.kernels import triton as triton_kernels
from x_ppo.kernels.common import default, exists
from x_ppo.kernels.mps import (
    can_use_mps,
    is_mps_kernel_available,
    mps_hpo_actor_loss,
    mps_ppo_actor_loss,
    mps_spo_actor_loss,
)
from x_ppo.kernels.triton import (
    can_use_triton,
    is_triton_kernel_available,
    triton_hpo_actor_loss,
    triton_ppo_actor_loss,
    triton_spo_actor_loss,
)

def is_fused_kernel_available() -> bool:
    return is_triton_kernel_available() or is_mps_kernel_available()

def resolve_kernels(
    use_fused_kernel: bool | None,
    action_log_probs: Tensor,
    old_action_log_probs: Tensor,
    advantages: Tensor,
    mask: Tensor | None = None
):
    if not default(use_fused_kernel, is_fused_kernel_available()):
        return None

    if exists(mask) and (not torch.is_tensor(mask) or mask.requires_grad):
        return None

    tensors = (action_log_probs, old_action_log_probs, advantages, mask)

    if action_log_probs.is_cuda and triton_kernels.can_use(*tensors):
        return triton_kernels

    if action_log_probs.device.type == 'mps' and mps_kernels.can_use(*tensors):
        return mps_kernels

    return None

__all__ = [
    'can_use_mps',
    'can_use_triton',
    'is_fused_kernel_available',
    'is_mps_kernel_available',
    'is_triton_kernel_available',
    'mps_hpo_actor_loss',
    'mps_ppo_actor_loss',
    'mps_spo_actor_loss',
    'resolve_kernels',
    'triton_hpo_actor_loss',
    'triton_ppo_actor_loss',
    'triton_spo_actor_loss',
]
