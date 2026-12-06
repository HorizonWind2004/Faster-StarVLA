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
import torch.nn.functional as F
from torch.utils.weak import WeakIdKeyDictionary

from starVLA.fast import _dispatch
from starVLA.fast.hidden_only import plain_linear

_MARK = "_starvla_repeated"  # (rows, repeats): what the processors read
# what each mark was made for, checked before a mark is trusted (eager): the tensor's graph node (grad_fn), version
# counter, requires_grad and storage (data_ptr / offset / shape / strides / dtype / device). An in-place change,
# detach_(), requires_grad_(), set_() or `.data =` changes one of them. Kept here, keyed by the tensor's identity, not on
# the tensor: a saved (torch.save, also with the default weights_only loading), pickled or copied marked tensor carries
# only the (rows, repeats) tuple, no node, so its mark is dropped when it is checked (the copy is another tensor, of no
# graph).
_nodes = WeakIdKeyDictionary()


def _node(state):
    return (state.grad_fn, state._version, state.requires_grad, state.data_ptr(), state.storage_offset(),
            tuple(state.shape), state.stride(), state.dtype, state.device)


def repeat_condition(states, repeats, dtype=None):
    """`states.repeat(repeats, 1, ...)` (then `.to(dtype)` if given), marked as `repeats` copies of the rows of
    `states` for condition_once. The same operations as without the mark, whatever STARVLA_FAST selects. A tensor
    made from it (a slice, a cast, a copy, a Parameter, an unpickled copy) carries no mark."""
    repeated = states.repeat(repeats, *([1] * (states.dim() - 1)))
    if dtype is not None:
        repeated = repeated.to(dtype)
    if not repeated.is_inference():  # an inference tensor has no version counter (and no training step uses one)
        setattr(repeated, _MARK, (states.shape[0], repeats))
        _nodes[repeated] = _node(repeated)
    return repeated


def _marked(state):
    """Is this conditioning tensor still exactly the graph node repeat_condition made? Drops a mark that no longer
    holds (then the tensor is projected as upstream, for good): changed in place, detached, made a leaf, given other
    storage, or given gradient hooks / retain_grad (which would see per-copy gradients)."""
    mark = getattr(state, _MARK, None)
    if mark is None:
        return False
    node = _nodes.get(state)
    if (node is not None and node == _node(state) and state.shape[0] == mark[0] * mark[1]
            and not state.retains_grad and not state._backward_hooks):
        return True
    setattr(state, _MARK, None)
    _nodes.pop(state, None)
    return False


class _ProjectOnce:
    """The attention processor of a cross-attention of a DiT with this path (diffusers' Attention calls it with the
    attention module): for marked conditioning, the key / value projections of the first copy only, repeated; every
    other call goes to the processor it replaced (diffusers' AttnProcessor2_0), unchanged. It holds no module, only
    that processor, so copies and DataParallel replicas of the DiT run their own projections."""

    def __init__(self, original):
        self.original = original

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args,
                 **kwargs):
        # eager: check the mark here too (a block called directly); a compiled block is reached through the DiT, whose
        # forward has checked it (Dynamo cannot read version counters without a graph break)
        mark = None if encoder_hidden_states is None else getattr(encoder_hidden_states, _MARK, None)
        if mark is not None and not torch.compiler.is_compiling() and not (
                _marked(encoder_hidden_states) and _plain_projections(attn)):
            mark = None
        if (mark is None or args or kwargs or hidden_states.ndim != 3 or attn.spatial_norm is not None
                or attn.group_norm is not None or attn.norm_cross or attn.residual_connection):
            return self.original(attn, hidden_states, encoder_hidden_states, attention_mask, temb, *args, **kwargs)
        # diffusers' AttnProcessor2_0 (0.36), with the projections of the conditioning made once per sample
        batch_size, sequence_length, _ = encoder_hidden_states.shape
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])
        query = attn.to_q(hidden_states)
        rows, repeats = mark[0], mark[1]
        first = encoder_hidden_states[:rows]
        key = attn.to_k(first).repeat(repeats, 1, 1)
        value = attn.to_v(first).repeat(repeats, 1, 1)
        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        hidden_states = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask, dropout_p=0.0,
                                                       is_causal=False)
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states / attn.rescale_output_factor


def _plain_projections(attn):
    """Key and value projections that are plain torch Linears without hooks (hidden_only.plain_linear): projecting
    one copy and repeating is then the same as projecting every copy. A hook or another forward may treat rows
    differently."""
    return plain_linear(attn.to_k) and plain_linear(attn.to_v)


def _check_marks(call, dit, args, kwargs):
    """State of the DiT's forward (see starVLA/fast/_dispatch.py): checks the marks of its conditioning once per
    forward, outside any compiled block (the processors then read the mark only), and says once if a training forward
    gets conditioning that is not marked."""
    states = kwargs["encoder_hidden_states"] if "encoder_hidden_states" in kwargs else (
        args[1] if len(args) > 1 else None)
    states = list(states) if isinstance(states, (list, tuple)) else [] if states is None else [states]
    marked = [_marked(state) for state in states]
    if any(marked) and not all(_plain_projections(block.attn1) for block in dit.transformer_blocks
                               if isinstance(getattr(block.attn1, "processor", None), _ProjectOnce)):
        for state in states:  # a projection with hooks (or another forward): every copy is projected, as upstream
            setattr(state, _MARK, None)
            _nodes.pop(state, None)
        if not _reported.get("projections"):
            _reported["projections"] = True
            print("[starVLA.fast] condition_once: a key / value projection of the action DiT has hooks or its own "
                  "forward; its conditioning is projected as upstream", flush=True)
    if states and not all(marked) and dit.training and not _reported.get("unmarked"):
        _reported["unmarked"] = True
        print(f"[starVLA.fast] condition_once: a training forward of the action DiT got conditioning that is not "
              f"marked as repeated ({sum(marked)} of {len(states)} tensors marked): those are projected as "
              f"upstream", flush=True)
    return call(*args, **kwargs)


_reported = {}


def _marks_repeated_condition(framework):
    for cls in type(framework).__mro__:
        if "forward" in vars(cls):
            return bool(vars(cls).get("marks_repeated_condition", False))
    return False


def apply(framework):
    """Framework hook: install on the framework's action DiT instances. False for a framework without one, or one
    whose forward does not mark its repeated conditioning, or whose cross-attentions run another processor than
    diffusers' AttnProcessor2_0."""
    try:
        from diffusers.models.attention_processor import AttnProcessor2_0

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
    attentions = [block.attn1 for dit in dits for block in dit.transformer_blocks
                  if getattr(getattr(block, "attn1", None), "is_cross_attention", False)]
    # exactly diffusers' processor (or ours over it): a subclass may compute something else, which the projected path
    # (a copy of AttnProcessor2_0) would skip
    if not all(type(a.processor) is AttnProcessor2_0
               or (type(a.processor) is _ProjectOnce and type(a.processor.original) is AttnProcessor2_0)
               for a in attentions):
        print("[starVLA.fast] condition_once: a cross-attention of the action DiT runs another attention processor "
              "than diffusers' AttnProcessor2_0; not applicable", flush=True)
        return False
    for attention in attentions:
        if not isinstance(attention.processor, _ProjectOnce):
            attention.processor = _ProjectOnce(attention.processor)
    for dit in dits:
        if _dispatch.state(dit, "forward", "condition_once") is None:
            _dispatch.install(dit, "forward", "condition_once", _check_marks)
    return True
