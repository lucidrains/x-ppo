"""DAgger distillation - one module, any action space.

A policy is any callable `state -> torch Distribution` (or raw continuous action
`Tensor`), or a pytree (tuple, dict, nested) of them for composite action spaces.
Anything with `log_prob` / `sample` works (categorical, one-hot, bernoulli,
normal, beta, a chunk of actions, a mixture of heads). The student is the
caller's - the distiller only ever calls it, so gradients only ever flow through
it, and the teacher is always evaluated under `torch.no_grad()`.

The whole ladder, simplest first:

    from x_ppo.dagger_distill import DaggerDistiller, kl_loss, mse_loss

    # 1. student and teacher in, one distill loss out - no env, no optimizer

    distiller = DaggerDistiller(student, teacher)

    distill_loss, student_out = distiller(states)
    distill_loss.backward()

    # 2. swap the objective (default: nll for distributions, mse for raw tensors)

    DaggerDistiller(student, teacher, loss_fn = kl_loss)     # soft - match distributions
    DaggerDistiller(student, teacher, loss_fn = mse_loss)    # deterministic - match means / tensors

    # 3. representation alignment - hook any layer of each, default 1 - cosine

    DaggerDistiller(student, teacher, student_layer = 'trunk.2', teacher_layer = 'blocks.4')

    # 4. composite action spaces need nothing new - return a pytree of heads,
    #    the nll sums over them and `best_action` maps the same structure

    def student(state):
        return dict(
            buttons = Bernoulli(logits = button_net(state)),
            arm = beta(arm_net(state).reshape(*state.shape[:-1], -1, 2))
        )

    DaggerDistiller(student, teacher)

    # 5. dict observations - each side reads its own subset, and labels may
    #    transform across action spaces

    def student_view(obs, info, step):     # deployable fields only
        return obs['state']

    def teacher_view(obs, info, step):     # privileged fields and all
        return obs

    DaggerDistiller(student, teacher,
        student_state_fn = student_view,
        teacher_obs_fn = teacher_view,     # teacher_state_fn refines the student's state instead
        label_transform = my_transform)    # (student state, action, info, step) -> student-space action

    # 6. hand it the env and it runs the whole DAgger loop - roll out (with
    #    optional beta teacher mixing), label every visited state, fit

    distiller = DaggerDistiller(
        student, teacher,
        env = env,
        optimizer = optimizer,
        buffer_device = 'cpu',              # keep uint8 image buffers on CPU
        history_windows = dict(vision = 3)  # episode-aware frame stacking, 1x RAM
    )
    distiller.pretrain(128, epochs = 4)     # teacher-rollout BC warmup

    for cycle in range(cycles):
        stats = distiller.step(collect_steps = 128, epochs = 2, beta = max(0., 1. - cycle / 5))

`kl_loss` and `mse_loss` re-evaluate a distribution teacher on its buffered
inputs at fit time - keep the teacher in eval mode. A raw-action teacher,
`recompute_teacher_out = False`, or a `label_transform` uses the stored action.

`state` is batched and may be a pytree (preserving non-float dtypes like `uint8`
images); `info` carries the env's info plus `episode_steps` and `collect_step`.
Pass `augment_fn` for training-only batch augmentation, `on_train_step` for EMA
or LR schedulers, and `aux_obs_fn` + `aux_loss_fn` (+ optional `aux_layer`) for
training-only privileged auxiliary supervision. Pass `return_loss_breakdown = True`
for `LossBreakdown(loss, policy, entropy, alignment, aux)`.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from einops import reduce
from torch import Tensor, is_tensor, nn
from torch.distributions import Bernoulli, Categorical, Distribution, OneHotCategorical
from torch.utils import _pytree as pytree
from torch_einops_utils import cast_tensor, cross_entropy, kl_divergence, masked_mean, maybe, pad_right_ndim_to

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

@contextmanager
def temporary_mode(fn, training: bool):
    if not isinstance(fn, nn.Module):
        yield
        return

    was_training = fn.training
    fn.train(training)
    try:
        yield
    finally:
        fn.train(was_training)

def to_torch_leaf(value, device: torch.device | None) -> Tensor:
    if is_tensor(value):
        return value.to(device) if exists(device) else value

    arr = np.asarray(value)
    if np.issubdtype(arr.dtype, np.floating):
        return cast_tensor(arr, dtype = torch.float32, device = device)

    return torch.as_tensor(arr, device = device)

def masked_loss_mean(losses: Tensor) -> Tensor:
    """Mean over finite entries, nan when nothing is usable."""

    finite = torch.isfinite(losses)

    if not finite.any():
        return losses.new_tensor(float('nan'))

    return masked_mean(torch.where(finite, losses, 0.), finite)

def reduce_loss(loss: Tensor) -> Tensor:
    return masked_loss_mean(loss) if loss.dim() > 0 else loss

def add_action_noise(actions, std: float):
    if std <= 0.:
        return actions

    return pytree.tree_map(lambda a: a + torch.randn_like(a) * std if a.is_floating_point() else a, actions)

def mix_actions(teacher_actions, student_actions, use_teacher: np.ndarray):
    ref = pytree.tree_leaves(teacher_actions)[0]
    mask = torch.as_tensor(use_teacher, dtype = torch.bool, device = ref.device)

    return pytree.tree_map(
        lambda t_a, s_a: torch.where(pad_right_ndim_to(mask, t_a.ndim), t_a, s_a),
        teacher_actions,
        student_actions
    )

# action spaces

DISCRETE_DISTRIBUTIONS = [Categorical, OneHotCategorical, Bernoulli]   # append custom families - probs or logits, sample(), log_prob()

def is_discrete(distr: Distribution) -> bool:
    return isinstance(distr, tuple(DISCRETE_DISTRIBUTIONS))

def is_policy_out(x) -> bool:
    """A distribution, or a pytree of them - composite action spaces."""

    if isinstance(x, Distribution):
        return True

    leaves = pytree.tree_leaves(x)
    return len(leaves) > 0 and all(isinstance(leaf, Distribution) for leaf in leaves)

def is_tensor_out(x) -> bool:
    """A raw continuous action tensor, or a pytree of them."""

    if is_tensor(x):
        return True

    leaves = pytree.tree_leaves(x)
    return len(leaves) > 0 and all(is_tensor(leaf) for leaf in leaves)

def policy_kind(policy_out) -> str:
    """`discrete` / `continuous` / `mixed` - across every head."""

    leaves = pytree.tree_leaves(policy_out)
    assert len(leaves) > 0, 'a policy output must hold at least one distribution or tensor'

    if all(is_tensor(leaf) for leaf in leaves):
        return 'continuous'

    assert all(isinstance(leaf, Distribution) for leaf in leaves), 'a policy output must hold all distributions or all raw action tensors'

    discrete = [is_discrete(head) for head in leaves]
    return 'discrete' if all(discrete) else 'continuous' if not any(discrete) else 'mixed'

def best_action(policy_out, sample = False) -> Tensor:
    """The action to hand an environment - sampled, or the mode / mean, mapped
    over a whole policy pytree if need be."""

    if is_tensor(policy_out):
        return policy_out

    if not isinstance(policy_out, Distribution):
        return pytree.tree_map(lambda head: best_action(head, sample = sample), policy_out)

    distr = policy_out

    if isinstance(distr, Bernoulli):
        return distr.sample() if sample else (distr.probs > 0.5).to(distr.probs.dtype)

    if is_discrete(distr):
        if sample:
            action = distr.sample()
            return action.argmax(dim = -1) if isinstance(distr, OneHotCategorical) else action

        probs = getattr(distr, 'probs', None)
        return probs.argmax(dim = -1) if exists(probs) else distr.logits.argmax(dim = -1)

    return distr.sample() if sample else default(getattr(distr, 'mode', None), distr.mean)

def to_log_prob_target(label: Tensor, distr: Distribution) -> Tensor:
    """Reshape and cast a stored label to what `distr.log_prob` expects."""

    if isinstance(distr, OneHotCategorical):
        return F.one_hot(label.reshape(distr.batch_shape).long(), distr.probs.shape[-1]).to(distr.probs.dtype)

    if isinstance(distr, Bernoulli):
        return label.reshape(distr.batch_shape + distr.event_shape).to(distr.probs.dtype)

    if is_discrete(distr):
        return label.reshape(distr.batch_shape).long()

    return label.reshape(distr.batch_shape + distr.event_shape).float()

def log_prob_sum(distr: Distribution, label: Tensor) -> Tensor:
    if isinstance(distr, (Categorical, OneHotCategorical)):
        if isinstance(distr, OneHotCategorical):
            label = label.argmax(dim = -1)

        label = label.reshape(distr.batch_shape).long()
        return reduce(-cross_entropy(distr.logits, label, reduction = 'none'), 'b ... -> b', 'sum')

    return reduce(distr.log_prob(label), 'b ... -> b', 'sum')

# objectives

def _to_categorical(distr: Distribution) -> Distribution:
    return distr._categorical if isinstance(distr, OneHotCategorical) else distr

def _leaf_kl(student_distr: Distribution, teacher_distr: Distribution, reverse: bool) -> Tensor:
    p, q = (student_distr, teacher_distr) if reverse else (teacher_distr, student_distr)
    return reduce(kl_divergence(_to_categorical(p), _to_categorical(q)), 'b ... -> b', 'sum')

def _action_mean(x):
    return x if is_tensor(x) else x.mean

def nll_loss(student_out, teacher_out = None, label = None, info = None) -> Tensor:
    """Per-sample negative log-likelihood of the teacher's action under the student."""

    head_losses = pytree.tree_map(lambda distr, target: -log_prob_sum(distr, to_log_prob_target(target, distr)), student_out, label)
    return sum(pytree.tree_leaves(head_losses))

def kl_loss(student_out, teacher_out = None, label = None, info = None, *, reverse = False) -> Tensor:
    """Per-sample KL between the two policies (default KL(teacher || student)).
    Falls back to nll when only actions are present."""

    if not exists(teacher_out):
        return nll_loss(student_out, teacher_out, label, info)

    head_losses = pytree.tree_map(lambda s, t: _leaf_kl(s, t, reverse), student_out, teacher_out)
    return sum(pytree.tree_leaves(head_losses))

def mse_loss(student_out, teacher_out = None, label = None, info = None) -> Tensor:
    """Per-sample MSE between mean actions (works for Distributions and raw tensors)."""

    targets = pytree.tree_map(_action_mean, teacher_out) if exists(teacher_out) else label
    head_losses = pytree.tree_map(
        lambda out, target: reduce(F.mse_loss(_action_mean(out), target.detach(), reduction = 'none'), 'b ... -> b', 'mean'),
        student_out,
        targets
    )
    return sum(pytree.tree_leaves(head_losses))

def uses_teacher_out(loss_fn) -> bool:
    fn = loss_fn.func if isinstance(loss_fn, partial) else loss_fn
    return fn in (kl_loss, mse_loss)

# alignment (repa) & loss breakdown

class LossBreakdown(NamedTuple):
    loss: Tensor
    policy: Tensor
    entropy: Tensor | None = None
    alignment: Tensor | None = None
    aux: Tensor | None = None

def detach_breakdown(breakdown: LossBreakdown) -> LossBreakdown:
    return LossBreakdown(*(maybe(Tensor.detach)(v) for v in breakdown))

def average_breakdowns(breakdowns: list[LossBreakdown]) -> LossBreakdown | None:
    if not breakdowns:
        return None

    def mean_field(name: str):
        vals = [getattr(b, name) for b in breakdowns if exists(getattr(b, name))]
        return torch.stack(vals).mean() if vals else None

    return LossBreakdown(*(mean_field(name) for name in LossBreakdown._fields))

def cosine_rep_loss(student_rep: Tensor, teacher_rep: Tensor) -> Tensor:
    """Per-sample 1 - cosine similarity between aligned representations."""

    return reduce(1. - F.cosine_similarity(student_rep, teacher_rep, dim = -1), 'b ... -> b', 'mean')

class CaptureActivation:
    """Grabs whatever a hooked module emits on its next forward."""

    def __init__(self, module: nn.Module):
        self.value = None
        self.handle = module.register_forward_hook(self._capture)

    def _capture(self, _, __, output):
        self.value = output

    def pop(self):
        value, self.value = self.value, None
        return value

    def require(self, source: str) -> Tensor:
        value = self.pop()
        assert exists(value), f"the hooked {source} layer did not fire - is it on the {source}'s forward path?"
        return value

def clear_captures(*captures: CaptureActivation | None):
    for cap in captures:
        if exists(cap):
            cap.pop()

def resolve_layer(model, layer, source = 'student') -> nn.Module:
    """A module, or a submodule name resolved against the model."""

    assert isinstance(layer, (str, nn.Module)), f'{source}_layer must be an nn.Module or a submodule name'

    if isinstance(layer, str):
        assert isinstance(model, nn.Module), f'cannot resolve {source}_layer {layer!r} - the {source} is not an nn.Module'
        try:
            return model.get_submodule(layer)
        except AttributeError:
            raise ValueError(f'{source}_layer {layer!r} not found in the {source}')

    return layer

# pytree ring buffer (with optional episode-aware temporal history chaining)

class _HistoryChain:
    """Tracks per-slot predecessor links so temporal windows replicate-pad across
    episode boundaries and ring-buffer wrap-around without duplicating frames."""

    def __init__(self, capacity: int, device: torch.device):
        self.device = device
        self.prev_slot = torch.zeros(capacity, dtype = torch.long, device = device)
        self.write_id = torch.full((capacity,), -1, dtype = torch.long, device = device)
        self.prev_write_id = torch.full((capacity,), -1, dtype = torch.long, device = device)
        self._next_wid = 0
        self._last_slot: Tensor | None = None
        self._last_wid: Tensor | None = None

    def link(self, idx: Tensor):
        n = idx.numel()

        if not exists(self._last_slot) or self._last_slot.numel() != n:
            self._last_slot = torch.full((n,), -1, dtype = torch.long, device = self.device)
            self._last_wid = torch.full((n,), -1, dtype = torch.long, device = self.device)

        wids = torch.arange(self._next_wid, self._next_wid + n, dtype = torch.long, device = self.device)
        self._next_wid += n

        has_prev = self._last_slot >= 0
        self.prev_slot[idx] = torch.where(has_prev, self._last_slot, idx)
        self.prev_write_id[idx] = torch.where(has_prev, self._last_wid, wids)
        self.write_id[idx] = wids

        self._last_slot = idx.clone()
        self._last_wid = wids

    def mark_done(self, done):
        if not exists(self._last_slot):
            return

        mask = torch.as_tensor(done, dtype = torch.bool, device = self.device).reshape(-1)
        self._last_slot[mask] = -1
        self._last_wid[mask] = -1

    def reset(self):
        self._last_slot = None
        self._last_wid = None

    def window_indices(self, idx: Tensor, window: int) -> Tensor:
        cur = idx
        chain = [cur]

        for _ in range(window - 1):
            prv = self.prev_slot[cur]
            valid = self.write_id[prv] == self.prev_write_id[cur]
            cur = torch.where(valid, prv, cur)
            chain.append(cur)

        return torch.stack(chain[::-1], dim = 1)

class _TreeBuffer:
    def __init__(self, capacity: int, device: torch.device, history_windows: dict[str, int] | int | None = None):
        self.capacity = capacity
        self.device = device
        self.leaves = None
        self.treedef = None
        self.history_windows = history_windows
        self.leaf_windows: list[int] | None = None

        if isinstance(history_windows, int):
            assert history_windows >= 1, 'history_windows must be >= 1'
            max_window = history_windows
        elif isinstance(history_windows, dict):
            assert all(isinstance(w, int) and w >= 1 for w in history_windows.values()), 'history_windows values must be ints >= 1'
            max_window = max(history_windows.values(), default = 1)
        else:
            assert not exists(history_windows), f'history_windows must be int, dict[str, int], or None, got {type(history_windows)}'
            max_window = 1

        self.chain = _HistoryChain(capacity, device) if max_window > 1 else None

    @property
    def has_history(self) -> bool:
        return exists(self.chain)

    def _init_storage(self, tree, leaves: list[Tensor], treedef):
        self.treedef = treedef
        self.leaves = [
            torch.zeros(
                self.capacity,
                *leaf.shape[1:],
                dtype = torch.float32 if leaf.is_floating_point() else leaf.dtype,
                device = self.device
            )
            for leaf in leaves
        ]

        if not self.has_history:
            self.leaf_windows = [1] * len(leaves)
        elif isinstance(self.history_windows, int):
            self.leaf_windows = [self.history_windows] * len(leaves)
        else:
            assert isinstance(tree, dict), 'dict history_windows requires a dict state'
            unknown = set(self.history_windows) - set(tree)
            assert not unknown, f'history_windows contains unknown keys: {sorted(unknown)}'
            win_tree = {k: pytree.tree_map(lambda _, w = self.history_windows.get(k, 1): w, v) for k, v in tree.items()}
            self.leaf_windows, _ = pytree.tree_flatten(win_tree)

    def write(self, tree, idx: Tensor):
        leaves, treedef = pytree.tree_flatten(tree)

        if not exists(self.leaves):
            self._init_storage(tree, leaves, treedef)

        idx = idx.to(device = self.device)

        for buf, leaf in zip(self.leaves, leaves):
            buf[idx] = leaf.detach().to(device = self.device, dtype = buf.dtype)

        if exists(self.chain):
            self.chain.link(idx)

    def mark_done(self, done):
        if exists(self.chain):
            self.chain.mark_done(done)

    def get(self, idx: Tensor, device: torch.device | None = None):
        if not exists(self.leaves):
            return None

        idx = idx.to(device = self.device)
        windows: dict[int, Tensor] = {}
        out = []

        for buf, w in zip(self.leaves, self.leaf_windows):
            if w > 1:
                if w not in windows:
                    windows[w] = self.chain.window_indices(idx, w)
                val = buf[windows[w]]
            else:
                val = buf[idx]

            out.append(val.to(device = device) if (exists(device) and val.device != device) else val)

        return pytree.tree_unflatten(out, self.treedef)

    def finite_mask(self, n: int) -> Tensor:
        mask = torch.ones(n, dtype = torch.bool, device = self.device)

        for buf in self.leaves:
            if buf.is_floating_point():
                mask &= reduce(torch.isfinite(buf[:n]), 'n ... -> n', 'all')

        return mask

# distiller

class DaggerDistiller:
    """Student + teacher -> `(distill loss, student out)`.

    Without an env it is a pure wrapper: the teacher labels whatever data it is
    handed and the loss comes back differentiable, the caller owning
    `.backward()` and the optimizer. With an env (+ optimizer) the same object
    runs the whole DAgger loop itself - `collect` rolls the student out and
    labels every visited state, `train` fits the student on the labelled
    buffer, `step` does both."""

    def __init__(
        self,
        student: Callable,
        teacher: Callable | None = None,
        *,
        env = None,
        teacher_action_fn: Callable | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        params = None,
        lr: float = 5e-4,
        # views - map raw observations to student / teacher inputs and labels
        student_state_fn: Callable | None = None,
        teacher_state_fn: Callable | None = None,
        teacher_obs_fn: Callable | None = None,
        label_transform: Callable | None = None,
        state_to_torch_fn: Callable | None = None,
        # objective
        loss_fn: Callable | None = None,
        entropy_weight: float = 0.0,
        teacher_sample: bool = False,
        action_kind: str = 'auto',
        recompute_teacher_out: bool | None = None,
        # representation alignment - hook a layer of each, default 1 - cosine
        student_layer = None,
        teacher_layer = None,
        rep_align_weight: float = 1.,
        rep_align_fn: Callable = cosine_rep_loss,
        rep_align_projector: nn.Module | None = None,
        # optional training-only privileged auxiliary supervision
        aux_obs_fn: Callable | None = None,
        aux_loss_fn: Callable | None = None,
        aux_layer = None,
        aux_loss_weight: float = 1.,
        # rollout, buffer and fitting
        buffer_size: int = 200_000,
        buffer_device = None,
        history_windows: dict[str, int] | int | None = None,
        augment_fn: Callable | None = None,
        on_train_step: Callable | None = None,
        max_samples: int | None = 65_536,
        batch_size: int = 1024,
        epochs: int = 2,
        max_grad_norm: float | None = 1.0,
        env_step_fn: Callable | None = None,
        action_to_env_fn: Callable | None = None,
        device = None,
    ):
        assert callable(student), 'student must be a callable state -> Distribution or Tensor'
        assert exists(teacher) or exists(teacher_action_fn), 'teacher or teacher_action_fn must be given'
        assert not exists(loss_fn) or callable(loss_fn), 'loss_fn must be callable'
        assert action_kind in ('auto', 'continuous', 'discrete', 'mixed'), f'unknown action_kind {action_kind}'

        if exists(env):
            assert exists(optimizer) or exists(params), 'the env loop needs an optimizer - pass one, or params (+ lr) to build it'

        if exists(aux_obs_fn) or exists(aux_layer):
            assert exists(aux_loss_fn), 'aux_obs_fn / aux_layer require aux_loss_fn'

        self.env = env
        self.student = student
        self.teacher = teacher
        self.teacher_action_fn = teacher_action_fn

        self.student_state_fn = student_state_fn
        self.teacher_state_fn = teacher_state_fn
        self.teacher_obs_fn = teacher_obs_fn
        self.label_transform = label_transform
        self.state_to_torch_fn = state_to_torch_fn

        self.loss_fn = loss_fn
        self.entropy_weight = entropy_weight
        self.teacher_sample = teacher_sample

        # kl / mse re-evaluate a distribution teacher at fit time unless raw-action or opted out

        can_query_teacher = exists(teacher) and not exists(teacher_action_fn) and not exists(label_transform)
        self.needs_teacher_out = bool(default(recompute_teacher_out, uses_teacher_out(loss_fn)) and can_query_teacher)
        self.buffer_teacher_input = self.needs_teacher_out and (exists(teacher_obs_fn) or exists(teacher_state_fn))

        # representation alignment

        self.student_capture = CaptureActivation(resolve_layer(student, student_layer)) if exists(student_layer) else None
        self.teacher_capture = CaptureActivation(resolve_layer(teacher, teacher_layer, 'teacher')) if exists(teacher_layer) else None

        assert exists(self.student_capture) == exists(self.teacher_capture), 'representation alignment needs both student_layer and teacher_layer'

        if exists(self.teacher_capture):
            assert exists(teacher) and not exists(teacher_action_fn), 'representation alignment needs the teacher called each step - pass it as `teacher`, not teacher_action_fn'

        self.rep_align_weight = rep_align_weight
        self.rep_align_fn = rep_align_fn
        self.rep_align_projector = rep_align_projector

        # optional auxiliary supervision

        self.aux_obs_fn = aux_obs_fn
        self.aux_loss_fn = aux_loss_fn
        self.aux_loss_weight = aux_loss_weight
        self.aux_capture = CaptureActivation(resolve_layer(student, aux_layer, 'student')) if exists(aux_layer) else None

        self.augment_fn = augment_fn
        self.on_train_step = on_train_step

        self.env_step_fn = env_step_fn
        self.action_to_env_fn = action_to_env_fn

        self.kind = None if action_kind == 'auto' else action_kind
        self.optimizer = optimizer if exists(optimizer) else (torch.optim.Adam(params, lr = lr) if exists(params) else None)

        # device - explicit, else the optimizer's, else leave tensors alone (env-free)

        opt_params = self._params()
        self.device = torch.device(device) if exists(device) else (opt_params[0].device if opt_params else None)
        self.buffer_device = torch.device(buffer_device) if exists(buffer_device) else default(self.device, torch.device('cpu'))

        self.buffer_size = buffer_size
        self.max_samples = max_samples
        self.batch_size = batch_size
        self.epochs = epochs
        self.max_grad_norm = max_grad_norm

        self.num_envs = int(getattr(env, 'num_envs', 1)) if exists(env) else 0
        self.episode_steps = np.zeros(self.num_envs, dtype = np.int64)
        self._use_teacher_env = np.zeros(self.num_envs, dtype = bool)

        self._state_buf = _TreeBuffer(buffer_size, self.buffer_device, history_windows = history_windows)
        self._action_buf = _TreeBuffer(buffer_size, self.buffer_device)
        self._teacher_input_buf = _TreeBuffer(buffer_size, self.buffer_device)
        self._rep_buf = _TreeBuffer(buffer_size, self.buffer_device)
        self._aux_buf = _TreeBuffer(buffer_size, self.buffer_device)
        self.count = 0

        self._last_obs = None
        self._last_info = {}

    @property
    def state_buffers(self):
        return self._state_buf.leaves

    @property
    def action_buffers(self):
        return self._action_buf.leaves

    @property
    def teacher_input_buffers(self):
        return self._teacher_input_buf.leaves

    @property
    def rep_buffer(self):
        return self._rep_buf.leaves[0] if exists(self._rep_buf.leaves) else None

    @property
    def aux_buffers(self):
        return self._aux_buf.leaves

    # helpers

    def _to_torch(self, obs):
        if exists(self.state_to_torch_fn):
            obs = self.state_to_torch_fn(obs)

        return pytree.tree_map(lambda v: to_torch_leaf(v, self.device), obs)

    def _resolve_kind(self, policy_out, source = 'student'):
        kind = policy_kind(policy_out)

        if exists(self.kind) and self.kind != kind:
            raise ValueError(f'{source} policy is {kind}, but the distiller already locked {self.kind}')

        self.kind = kind

    def _params(self):
        if not exists(self.optimizer):
            return []

        return [p for group in self.optimizer.param_groups for p in group['params']]

    def reset_env(self):
        """Force the next collect() to reset the env and clear history chains."""

        self._last_obs = None
        self._last_info = {}
        self.episode_steps[:] = 0
        if exists(self._state_buf.chain):
            self._state_buf.chain.reset()

    # teacher labels

    def _teacher_input(self, obs, state, info, step):
        if exists(self.teacher_obs_fn):
            return self.teacher_obs_fn(obs, info, step)

        return self.teacher_state_fn(state, info, step) if exists(self.teacher_state_fn) else state

    @torch.no_grad()
    def _teacher_label(self, teacher_input, state, info, step):
        action = self.teacher_action_fn(teacher_input, info, step) if exists(self.teacher_action_fn) else self.teacher(teacher_input)
        teacher_out = None

        if is_policy_out(action):
            teacher_out = action
            self._resolve_kind(teacher_out, source = 'teacher')
            action = best_action(teacher_out, sample = self.teacher_sample)
        elif any(isinstance(leaf, Distribution) for leaf in pytree.tree_leaves(action)):
            raise ValueError('the teacher output mixes distributions and raw actions - return all distributions, or all raw actions')

        if exists(self.label_transform):
            action = self.label_transform(state, action, info, step)

        return action, teacher_out

    @torch.no_grad()
    def _teacher_distribution(self, teacher_input):
        out = self.teacher(teacher_input)
        clear_captures(self.teacher_capture)
        return out if is_policy_out(out) else None

    # loss

    def _leaf_nll(self, student_distr: Distribution, label: Tensor) -> Tensor:
        target = to_log_prob_target(label, student_distr)
        finite = None

        if target.is_floating_point():
            mask = reduce(torch.isfinite(target), 'b ... -> b', 'all')

            if not mask.all():
                if not mask.any():
                    return student_distr.mean.sum() * float('nan')

                finite = mask
                target = target.clone()
                target[~finite] = student_distr.mean[~finite].detach()

        nll = -log_prob_sum(student_distr, target)
        return masked_mean(nll, finite) if exists(finite) else nll.mean()

    def _policy_loss(self, student_out, label, teacher_out = None, info = None) -> Tensor:
        if exists(self.loss_fn):
            return reduce_loss(self.loss_fn(student_out, teacher_out, label, info))

        if is_tensor_out(student_out):
            return reduce_loss(mse_loss(student_out, teacher_out, label, info))

        head_losses = pytree.tree_map(self._leaf_nll, student_out, label)
        return sum(pytree.tree_leaves(head_losses))

    def _alignment_loss(self, student_rep: Tensor, teacher_rep: Tensor) -> Tensor:
        if exists(self.rep_align_projector):
            student_rep = self.rep_align_projector(student_rep)

        assert student_rep.shape == teacher_rep.shape, f'alignment shapes {tuple(student_rep.shape)} vs {tuple(teacher_rep.shape)} - pick matching layers or pass rep_align_projector'

        return masked_loss_mean(self.rep_align_fn(student_rep, teacher_rep.detach()))

    def _loss(self, student_out, label, teacher_out = None, info = None, teacher_rep = None, aux_target = None) -> LossBreakdown:
        policy = self._policy_loss(student_out, label, teacher_out, info)
        total = policy
        entropy = alignment = aux = None

        if self.entropy_weight > 0.:
            assert is_policy_out(student_out), 'entropy_weight > 0 requires Distribution outputs from student'
            entropy = sum(reduce(distr.entropy(), 'b ... -> b', 'sum').mean() for distr in pytree.tree_leaves(student_out))
            total = total - self.entropy_weight * entropy

        if exists(self.student_capture):
            assert exists(teacher_rep), 'alignment has no teacher representation - the teacher layer must fire'
            alignment = self._alignment_loss(self.student_capture.require('student'), teacher_rep)
            total = total + self.rep_align_weight * alignment

        if exists(self.aux_loss_fn) and exists(aux_target):
            aux_in = self.aux_capture.require('student aux') if exists(self.aux_capture) else student_out
            aux = reduce_loss(self.aux_loss_fn(aux_in, aux_target))
            total = total + self.aux_loss_weight * aux
        else:
            clear_captures(self.aux_capture)

        return LossBreakdown(total, policy, entropy, alignment, aux)

    # env-free

    def __call__(self, state, teacher_state = None, *, aux_target = None, info = None, step = 0, return_loss_breakdown = False) -> tuple[Tensor, Distribution]:
        """Distill one batch directly - no env involved. Returns
        `(distill_loss, student_out)` (or `(LossBreakdown, student_out)`)."""

        info = default(info, {})

        obs = self._to_torch(state)
        state = self.student_state_fn(obs, info, step) if exists(self.student_state_fn) else obs

        student_out = self.student(state)
        self._resolve_kind(student_out)

        teacher_input = self._to_torch(teacher_state) if exists(teacher_state) else self._teacher_input(obs, state, info, step)
        label, teacher_out = self._teacher_label(teacher_input, state, info, step)

        if exists(aux_target):
            aux_target = self._to_torch(aux_target)
        elif exists(self.aux_obs_fn):
            aux_target = self.aux_obs_fn(obs, info, step)

        teacher_rep = self.teacher_capture.require('teacher') if exists(self.teacher_capture) else None
        breakdown = self._loss(student_out, label, teacher_out, info, teacher_rep, aux_target = aux_target)

        return (breakdown, student_out) if return_loss_breakdown else (breakdown.loss, student_out)

    # rollout & buffer

    def _init_beta_mask(self, beta: float, episode_level_beta: bool):
        if self.num_envs == 0:
            return

        if beta <= 0. or beta >= 1.:
            self._use_teacher_env[:] = beta >= 1.
        elif episode_level_beta:
            n_teacher = int(round(beta * self.num_envs))
            self._use_teacher_env[:] = False
            if n_teacher > 0:
                self._use_teacher_env[np.random.permutation(self.num_envs)[:n_teacher]] = True

    def _select_actions(self, label, student_out, *, sample: bool, beta: float, episode_level_beta: bool, student_noise: float):
        if beta >= 1.:
            return label

        student_actions = add_action_noise(best_action(student_out, sample = sample), student_noise)

        if beta <= 0.:
            return student_actions

        n = pytree.tree_leaves(label)[0].shape[0]
        use_teacher = self._use_teacher_env if (episode_level_beta and len(self._use_teacher_env) == n) else (np.random.rand(n) < beta)
        return mix_actions(label, student_actions, use_teacher)

    def _store_targets(self, idx: Tensor, target, *, teacher_rep = None, teacher_input = None, aux_target = None):
        self._action_buf.write(target, idx)

        for buf, val in (
            (self._teacher_input_buf, teacher_input),
            (self._rep_buf, teacher_rep),
            (self._aux_buf, aux_target),
        ):
            if exists(val):
                buf.write(val, idx)

    @torch.no_grad()
    def collect(
        self,
        steps: int,
        sample = True,
        teacher_acts = False,
        *,
        beta: float | None = None,
        episode_level_beta: bool = True,
        student_noise: float = 0.0,
    ) -> dict:
        """Roll a policy for `steps`, labelling every visited state with the teacher.
        `beta` in [0, 1] sets the DAgger teacher-mixing probability (1 = teacher, 0 = student)."""

        if not exists(self.env):
            raise RuntimeError('no env was given - the env-free distiller is called with data: distiller(state) -> (distill_loss, student_out)')

        resolved_beta = float(default(beta, 1.0 if teacher_acts else 0.0))
        assert 0. <= resolved_beta <= 1., f'beta must be in [0, 1], got {resolved_beta}'

        if resolved_beta > 0.:
            assert not exists(self.label_transform), 'teacher rollout needs untransformed actions'

        self._init_beta_mask(resolved_beta, episode_level_beta)
        before = self.count

        with temporary_mode(self.student, training = False):
            for step in range(steps):
                self._collect_step(step, sample, beta = resolved_beta, episode_level_beta = episode_level_beta, student_noise = student_noise)

        return dict(labeled = self.count - before, buffer = min(self.count, self.buffer_size), beta = resolved_beta)

    def pretrain(self, steps: int, epochs = None, return_loss_breakdown = False) -> dict:
        """Teacher-rollout behavior cloning, then one supervised fit."""

        return {**self.collect(steps, teacher_acts = True), **self.train(epochs = epochs, return_loss_breakdown = return_loss_breakdown)}

    @torch.no_grad()
    def _collect_step(
        self,
        step: int,
        sample: bool,
        *,
        beta: float = 0.0,
        episode_level_beta: bool = True,
        student_noise: float = 0.0,
    ):
        if not exists(self._last_obs):
            out = self.env.reset()
            self._last_obs = out[0] if isinstance(out, (tuple, list)) else out
            if exists(self._state_buf.chain):
                self._state_buf.chain.reset()

        info = dict(self._last_info, episode_steps = self.episode_steps.copy(), collect_step = step)

        obs = self._to_torch(self._last_obs)
        state = self.student_state_fn(obs, info, step) if exists(self.student_state_fn) else obs

        n = pytree.tree_leaves(state)[0].shape[0]
        idx = (self.count + torch.arange(n, device = self.buffer_device)) % self.buffer_size
        self._state_buf.write(state, idx)

        student_input = self._state_buf.get(idx, device = self.device) if self._state_buf.has_history else state

        student_out = self.student(student_input)
        self._resolve_kind(student_out)
        clear_captures(self.student_capture, self.aux_capture)

        teacher_input = self._teacher_input(obs, student_input, info, step)
        label, teacher_out = self._teacher_label(teacher_input, student_input, info, step)

        if not exists(teacher_out):
            self.needs_teacher_out = False
            self.buffer_teacher_input = False

        self._store_targets(
            idx,
            label,
            teacher_rep = self.teacher_capture.require('teacher') if exists(self.teacher_capture) else None,
            teacher_input = teacher_input if self.buffer_teacher_input else None,
            aux_target = self.aux_obs_fn(obs, info, step) if exists(self.aux_obs_fn) else None,
        )
        self.count += n

        actions = self._select_actions(label, student_out, sample = sample, beta = beta, episode_level_beta = episode_level_beta, student_noise = student_noise)

        if exists(self.action_to_env_fn):
            actions = self.action_to_env_fn(actions)

        obs, _, term, trunc, step_info = default(self.env_step_fn, self.env.step)(actions)

        self._last_obs = obs
        self._last_info = dict(step_info) if isinstance(step_info, dict) else {}

        done = np.asarray(term, dtype = bool).reshape(-1) | np.asarray(trunc, dtype = bool).reshape(-1)
        self.episode_steps += 1
        self.episode_steps[done] = 0
        self._state_buf.mark_done(done)

        if episode_level_beta and 0. < beta < 1. and done.any():
            self._use_teacher_env[done] = np.random.rand(int(done.sum())) < beta

    # train

    def _fit_batch(self, idx: Tensor, params: list[Tensor]) -> LossBreakdown | None:
        states = self._state_buf.get(idx, device = self.device)
        if exists(self.augment_fn):
            states = self.augment_fn(states)

        label = self._action_buf.get(idx, device = self.device)
        student_out = self.student(states)

        teacher_out = None
        if self.needs_teacher_out:
            teacher_inputs = default(self._teacher_input_buf.get(idx, device = self.device), states)
            teacher_out = self._teacher_distribution(teacher_inputs)

        breakdown = self._loss(
            student_out,
            label,
            teacher_out = teacher_out,
            teacher_rep = self._rep_buf.get(idx, device = self.device),
            aux_target = self._aux_buf.get(idx, device = self.device),
        )
        loss = breakdown.loss

        # beta nll gradients spike - skip bad batches, clip the rest

        self.optimizer.zero_grad(set_to_none = True)

        if not torch.isfinite(loss):
            return None

        loss.backward()

        if exists(self.max_grad_norm):
            torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm)

        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in params):
            return None

        self.optimizer.step()

        if exists(self.on_train_step):
            self.on_train_step()

        return detach_breakdown(breakdown)

    def train(self, epochs = None, batch_size = None, max_samples = None, return_loss_breakdown = False) -> dict:
        """Supervised fit of the student on the labelled buffer."""

        epochs = default(epochs, self.epochs)
        batch_size = default(batch_size, self.batch_size)
        max_samples = default(max_samples, self.max_samples)

        n = min(self.count, self.buffer_size)

        if not exists(self.optimizer) or n == 0:
            stats = dict(loss = float('nan'), samples = n, grad_steps = 0)
            return {**stats, 'loss_breakdown': None} if return_loss_breakdown else stats

        indices = torch.arange(n, device = self.buffer_device)

        if not exists(self.loss_fn):
            indices = indices[self._action_buf.finite_mask(n)]

        if exists(max_samples) and indices.numel() > max_samples:
            indices = indices[torch.randperm(indices.numel(), device = self.buffer_device)[:max_samples]]

        n = indices.numel()
        params = self._params()
        breakdowns: list[LossBreakdown] = []

        with temporary_mode(self.student, training = True):
            for _ in range(max(1, epochs)):
                perm = indices[torch.randperm(n, device = self.buffer_device)]

                for idx in perm.split(batch_size):
                    step_bd = self._fit_batch(idx, params)
                    if exists(step_bd):
                        breakdowns.append(step_bd)

        avg_breakdown = average_breakdowns(breakdowns)
        loss_val = float(avg_breakdown.loss) if exists(avg_breakdown) else float('nan')

        stats = dict(loss = loss_val, samples = n, grad_steps = len(breakdowns))
        return {**stats, 'loss_breakdown': avg_breakdown} if return_loss_breakdown else stats

    def step(
        self,
        collect_steps: int,
        epochs = None,
        sample = True,
        return_loss_breakdown = False,
        *,
        beta: float | None = None,
        episode_level_beta: bool = True,
        student_noise: float = 0.0,
    ) -> dict:
        """One full DAgger round: roll out, label with the teacher, fit."""

        return {
            **self.collect(collect_steps, sample = sample, beta = beta, episode_level_beta = episode_level_beta, student_noise = student_noise),
            **self.train(epochs = epochs, return_loss_breakdown = return_loss_breakdown)
        }

# demo

if __name__ == '__main__':
    from torch.distributions import Bernoulli, Normal

    torch.manual_seed(0)

    student_net, teacher_net = nn.Linear(2, 2), nn.Linear(2, 2)

    with torch.no_grad():
        teacher_net.weight.mul_(2.)

    def student(state):
        return Normal(student_net(state), 1.)

    def teacher(state):
        return Normal(teacher_net(state), 0.1)

    # 1. the whole API - student and teacher in, one distill loss out

    distiller = DaggerDistiller(student, teacher)
    optimizer = torch.optim.Adam(student_net.parameters(), lr = 1e-2)

    for _ in range(100):
        states = torch.randn(32, 2)
        distill_loss, student_distr = distiller(states)

        optimizer.zero_grad()
        distill_loss.backward()
        optimizer.step()

    print(f'[wrap]      distill loss {distill_loss.item():.3f} | student out {tuple(student_distr.mean.shape)}')

    # 2. the objective is one argument - nll default, soft kl, deterministic mse

    soft = DaggerDistiller(student, teacher, loss_fn = kl_loss)
    soft_loss, _ = soft(torch.randn(32, 2))

    deterministic = DaggerDistiller(student, teacher, loss_fn = mse_loss)
    mse, _ = deterministic(torch.randn(32, 2))

    print(f'[losses]    soft kl {soft_loss.item():.3f} | mse {mse.item():.3f}')

    # 3. representation alignment + loss breakdown - hook any layer of each

    class Tiny(nn.Module):
        def __init__(self, dim = 8):
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(2, dim), nn.Tanh())
            self.head = nn.Linear(dim, 2)

        def forward(self, state):
            return Normal(self.head(self.trunk(state)), 0.2)

    breakdown, _ = DaggerDistiller(Tiny(), Tiny(), student_layer = 'trunk.1', teacher_layer = 'trunk.1')(torch.randn(16, 2), return_loss_breakdown = True)

    print(f'[align]     loss {breakdown.loss.item():.3f} | policy {breakdown.policy.item():.3f} | alignment {breakdown.alignment.item():.3f}')

    # 4. composite action spaces - a pytree of heads works just the same

    button_net, arm_net = nn.Linear(2, 2), nn.Linear(2, 2)

    def composite_student(state):
        return dict(
            buttons = Bernoulli(logits = button_net(state)),
            arm = Normal(arm_net(state), 0.2)
        )

    def composite_teacher(state):
        return dict(
            buttons = Bernoulli(logits = teacher_net(state)),
            arm = Normal(arm_net(state), 0.1)
        )

    composite = DaggerDistiller(composite_student, composite_teacher)
    composite_loss, composite_out = composite(torch.randn(16, 2))
    composite_action = best_action(composite_out)

    print(f'[composite] loss {composite_loss.item():.3f} | actions {tuple(composite_action["buttons"].shape)} {tuple(composite_action["arm"].shape)}')

    # 5. views - the env hands back a dict observation and each side reads its
    #    own subset of it: the student drops the privileged field, the teacher
    #    keeps it, and labels map across action spaces

    wider_net = nn.Linear(3, 2)

    def wider_teacher(teacher_state):
        return Normal(wider_net(teacher_state), 0.1)

    def student_state_fn(obs, info, step):
        return obs['state']

    def teacher_obs_fn(obs, info, step):
        return torch.cat([obs['state'], obs['privileged']], -1)

    def label_transform(state, action, info, step):
        return action * 0.5

    hooked = DaggerDistiller(student, wider_teacher, student_state_fn = student_state_fn, teacher_obs_fn = teacher_obs_fn, label_transform = label_transform)
    hook_loss, _ = hooked(dict(state = torch.randn(32, 2), privileged = torch.randn(32, 1)), info = dict(phase = 0.3), step = 5)

    print(f'[hooks]     hook loss {hook_loss.item():.3f}')

    # 6. hand it the env and it runs the whole DAgger loop itself

    class ToyEnv:
        num_envs = 8

        def __init__(self):
            self.state = torch.randn(self.num_envs, 2)

        def reset(self):
            self.state = torch.randn(self.num_envs, 2)
            return self.state, {}

        def step(self, actions):
            self.state = 0.9 * self.state + 0.1 * actions
            zeros = torch.zeros(self.num_envs)
            return self.state, zeros, zeros.bool(), zeros.bool(), {}

    auto = DaggerDistiller(student, teacher, env = ToyEnv(), optimizer = optimizer)

    for cycle in range(5):
        stats = auto.step(collect_steps = 32, epochs = 2)
        print(f'[auto]      cycle {cycle} | labeled {stats["labeled"]} | loss {stats["loss"]:.3f}')
