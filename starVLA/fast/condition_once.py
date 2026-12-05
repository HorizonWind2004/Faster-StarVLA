"""Project the action head's conditioning once per sample instead of once per repeated copy.

The flow-matching frameworks train several noise levels per sample: they repeat the VLM's hidden states R times
(`last_hidden.repeat(repeated_diffusion_steps, 1, 1)`, R = 8 for the GR00T head) and hand the R x batch rows to the
action DiT. Every cross-attention layer then projects all of them to keys and values, in fp32: R identical copies
of the largest matrix products of the head (about 150 conditioning tokens of the VLM's width, against a few dozen
action tokens). Here the two projections run on the first copy and the result is repeated.

Nothing is inferred from values. A framework states the repetition where it makes it: `repeat_condition(states, R)`
is the same `states.repeat(R, 1, 1)` as before (optionally followed by the same cast) and marks the result as R
copies of the rows of `states`. Only such a marked tensor is projected once: its copies are equal by construction,
and their gradients meet in `states` through the repeat either way (here they are summed after the projection instead
of before, so results differ in rounding). Conditioning that is not marked (another call site, a tensor made some other
way, a marked tensor changed in place or set to require gradients after it was marked) is projected as upstream does.
Two conditioning tensors that merely have equal values are independent variables and are never merged.

The path applies to a framework that has an action DiT and whose class (the one that defines its `forward`) states
that it marks its conditioning with `marks_repeated_condition = True`. It is installed on that framework's DiT
instances only. The mark travels with the tensor, so the path holds for concurrent forwards in several threads, for
other models in the process and in gradient-checkpoint recomputation.
"""

import torch
from starVLA.fast import _owned

_MARK = "_starvla_repeated"  # (rows, repeats): what the projections read
_NODE = "_starvla_repeated_node"  # what the mark was made for: checked before a mark is trusted (eager code only)


def _node(state):
    """What makes a tensor the output of one repeat in the autograd graph: its graph node (grad_fn), version counter
    and requires_grad, and its storage (data_ptr / offset / shape / strides / dtype / device). Any in-place change,
    detach_(), requires_grad_(), set_() or `.data =` assignment changes one of them."""
    return (state.grad_fn, state._version, state.requires_grad, state.data_ptr(), state.storage_offset(),
            tuple(state.shape), state.stride(), state.dtype, state.device)


def repeat_condition(states, repeats, dtype=None):
    """`states.repeat(repeats, 1, ...)` (then `.to(dtype)` if given), marked as `repeats` copies of the rows of
    `states` for condition_once. The same operations as without the mark, whatever STARVLA_FAST selects. A tensor
    made from it (a slice, a cast, a copy, a Parameter) carries no mark."""
    repeated = states.repeat(repeats, *([1] * (states.dim() - 1)))
    if dtype is not None:
        repeated = repeated.to(dtype)
    if not repeated.is_inference():  # an inference tensor has no version counter (and no training step uses one)
        setattr(repeated, _MARK, (states.shape[0], repeats))
        setattr(repeated, _NODE, _node(repeated))
    return repeated


def _marked(state):
    """Is this conditioning tensor still exactly the graph node repeat_condition made? Drops a mark that no longer
    holds (then the tensor is projected as upstream, for good): changed in place, detached, made a leaf, given other
    storage, or given gradient hooks / retain_grad (which would see per-copy gradients)."""
    mark = getattr(state, _MARK, None)
    if mark is None:
        return False
    if (getattr(state, _NODE, None) == _node(state) and state.shape[0] == mark[0] * mark[1]
            and not state.retains_grad and not state._backward_hooks):
        return True
    for name in (_MARK, _NODE):
        if hasattr(state, name):
            delattr(state, name)
    return False


class _OnInstance(_owned.Owned):
    """A module's `forward`, replaced on the instance by an object that holds the module (deep copies and pickling
    keep working, and only this instance is affected)."""

    def __init__(self, owner):
        self.owner = owner
        self.replaced = vars(owner).get("forward")

    def original(self, *args, **kwargs):
        if self.replaced is not None:
            return self.replaced(*args, **kwargs)
        return type(self.owner).forward(self.owner, *args, **kwargs)


class _ProjectOnce(_OnInstance):
    """A cross-attention key / value projection: on a marked conditioning tensor, the first copy only, repeated."""

    def __call__(self, states, *args, **kwargs):
        # eager: the mark is checked here as well (a direct call); compiled blocks are reached through the DiT, whose
        # forward has checked it (Dynamo cannot read version counters without a graph break)
        if not torch.compiler.is_compiling() and not _marked(states):
            return self.original(states, *args, **kwargs)
        mark = getattr(states, _MARK, None)
        if mark is None:
            return self.original(states, *args, **kwargs)
        rows, repeats = mark[0], mark[1]
        projected = self.original(states[:rows], *args, **kwargs)
        return projected.repeat(repeats, *([1] * (projected.dim() - 1)))


class _CheckMarks(_OnInstance):
    """The DiT: checks the marks of its conditioning once per forward, outside any compiled block (the projections
    then read the mark only), and says once if a training forward gets conditioning that is not marked."""

    reported = False

    def __call__(self, *args, **kwargs):
        states = kwargs["encoder_hidden_states"] if "encoder_hidden_states" in kwargs else (
            args[1] if len(args) > 1 else None)
        states = list(states) if isinstance(states, (list, tuple)) else [] if states is None else [states]
        marked = [_marked(state) for state in states]
        if states and not all(marked) and self.owner.training and not self.reported:
            self.reported = True
            print(f"[starVLA.fast] condition_once: a training forward of the action DiT got conditioning that is not "
                  f"marked as repeated ({sum(marked)} of {len(states)} tensors marked): those are projected as "
                  f"upstream", flush=True)
        return self.original(*args, **kwargs)


def _marks_repeated_condition(framework):
    for cls in type(framework).__mro__:
        if "forward" in vars(cls):
            return bool(vars(cls).get("marks_repeated_condition", False))
    return False


def apply(framework):
    """Framework hook: install on the framework's action DiT instances. False for a framework without one, or one
    whose forward does not mark its repeated conditioning."""
    try:
        from starVLA.model.modules.action_model.flow_matching_head.cross_attention_dit import DiT
    except ImportError:
        return False
    dits = [module for module in framework.modules() if isinstance(module, DiT)]
    if not dits:
        return False
    if not _marks_repeated_condition(framework):
        print(f"[starVLA.fast] condition_once: {type(framework).__name__} does not mark its repeated conditioning "
              f"(starVLA.fast.condition_once.repeat_condition), so nothing tells which rows are copies", flush=True)
        return False
    for dit in dits:
        if isinstance(vars(dit).get("forward"), _CheckMarks):
            continue
        for block in dit.transformer_blocks:
            attention = getattr(block, "attn1", None)
            if getattr(attention, "is_cross_attention", False):
                for projection in (attention.to_k, attention.to_v):
                    _owned.install(projection, "forward", _ProjectOnce(projection))
        _owned.install(dit, "forward", _CheckMarks(dit))
    return True
