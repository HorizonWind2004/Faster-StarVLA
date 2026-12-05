"""No vocabulary logits for callers that only read hidden states.

Most frameworks condition their action head on the backbone's hidden states:

    outputs = vlm(**inputs, output_hidden_states=True, return_dict=True)
    last_hidden = outputs.hidden_states[-1]

The Hugging Face `...ForConditionalGeneration` wrapper then also projects every position onto the vocabulary
(batch x tokens x 150 k logits, forward and backward), which nobody reads. With this fast path such a call (hidden
states requested, no labels) runs the wrapper's own forward with the language-model head switched off, so every
other field of the output is exactly what upstream returns, including whichever convention the wrapper has for
hidden_states[-1]. `logits` is computed on first access, so a caller that does read it still gets the upstream
value. Calls with labels, or without output_hidden_states=True, are untouched.

Applies to every backbone whose model has an `lm_head`. The first such call runs the default forward unchanged and
watches the head: the head is skipped from the second call on only if the wrapper called it once and returned its
output as the logits. Otherwise (post-processed logits: Gemma 2's soft-capping; several head calls) the path says it
is not applicable and the default forward is used. Nothing runs twice, so caches, buffers, hooks and the random
stream see one forward. A wrapper that starts post-processing its logits after that first call (a changed config)
is not supported: the call raises an error that says so.

What such a call returns is a `HiddenOnlyOutput`, not the transformers ModelOutput itself: attribute, key, index and
slice access, iteration, keys() / values() / items() and to_tuple() behave as on the wrapper's output with its
logits (in the same order), but it is not an instance of ModelOutput; and `logits`, when it is read, is computed at
that moment, in the context the forward called the head in (gradient mode, inference mode, autocast), not in the
reader's. Reading it after the head's weights (or its input) were changed in place raises an error instead of
returning logits of the new weights.

The replaced `forward` of the model and of its head are instances of module-level classes that hold their module,
not closures: they report the signature of the forward they replace (transformers' generate() inspects it to decide
which inputs to build), a deep copy of the model gets its own, and the model stays picklable.
"""
import dataclasses
import inspect
import threading

import torch
from starVLA.fast import _owned


class _Call(threading.local):
    """The hidden-only call in progress in this thread: the head whose call is recorded instead of run."""

    head = None
    head_call = None  # the recorded call of the head (_HeadCall)
    head_calls = 0
    observing = None  # the head watched during a model's first hidden-only call (which runs the default forward)
    observed = None


_call = _Call()


def _state(tensor):
    """What changes when a tensor's values change: its version counter (in-place updates; an inference tensor has
    none), dtype and device (`.half()` / `.to()` swap a parameter's data without a version change)."""
    return (None if tensor.is_inference() else tensor._version, tensor.dtype, tensor.device)


class _HeadCall:
    """The call of the head that a hidden-only forward recorded instead of running: its input, and the context the
    forward ran it in (gradient mode, inference mode, autocast), so that logits read later are the ones the forward
    would have computed. The version counters of the input and of the head's parameters show an in-place change made
    after the forward (an optimizer step), after which those logits cannot be computed any more."""

    def __init__(self, head, hidden_states):
        device = hidden_states.device.type
        self.input = hidden_states
        self.grad, self.inference = torch.is_grad_enabled(), torch.is_inference_mode_enabled()
        self.autocast = (device, torch.get_autocast_dtype(device), torch.is_autocast_enabled(device),
                         torch.is_autocast_cache_enabled())
        self.parameters = tuple(head.parameters())
        self.versions = [_state(t) for t in (hidden_states, *self.parameters)]

    def run(self, head):
        parameters = tuple(head.parameters())
        if len(parameters) != len(self.parameters) or any(a is not b for a, b in zip(parameters, self.parameters)) \
                or any(_state(t) != state for t, state in zip((self.input, *parameters), self.versions)):
            raise RuntimeError(
                "hidden_only: the logits of this output were not computed during the forward (the STARVLA_FAST path "
                "hidden_only skips them), and the language-model head's weights or its input have been changed since "
                "then (in place, converted, or replaced), so they cannot be computed now. Read `logits` before the update, or leave "
                "hidden_only out of STARVLA_FAST (e.g. STARVLA_FAST=exact,-hidden_only).")
        device, dtype, enabled, cache = self.autocast
        with torch.inference_mode(self.inference), torch.set_grad_enabled(self.grad), \
                torch.autocast(device, dtype=dtype, enabled=enabled, cache_enabled=cache):
            return head(self.input)  # the module, so that its hooks run (DeepSpeed ZeRO-3)


class HiddenOnlyOutput:
    """The wrapper's outputs, with the language-model head applied only if `logits` is read."""

    def __init__(self, outputs, head, head_call):
        self._outputs = outputs
        self._head = head
        self._head_call = head_call
        self._logits = None

    @property
    def logits(self):
        if self._logits is None:
            self._logits = self._head_call.run(self._head)
        return self._logits

    def __getstate__(self):
        """Pickling or copying the output reads it: the logits are computed now (version counters do not survive
        pickling), and the copy holds them like any ModelOutput."""
        return {"_outputs": self._outputs, "_head": None, "_head_call": None, "_logits": self.logits}

    def __setstate__(self, state):
        vars(self).update(state)

    def copy(self):  # ModelOutput.copy(): the wrapper's own type, with its logits
        outputs = self._outputs
        return type(outputs)(dict(self.items())) if dataclasses.is_dataclass(outputs) else dict(self.items())

    def __eq__(self, other):  # as a mapping, like ModelOutput (an OrderedDict)
        return dict(self.items()) == (dict(other.items()) if callable(getattr(other, "items", None)) else other)

    def __ne__(self, other):
        return not self == other

    __hash__ = None

    def __getattr__(self, name):  # hidden_states, past_key_values, attentions, loss, ...
        if name.startswith("__") or name in ("_outputs", "_head", "_head_call", "_logits"):
            raise AttributeError(name)  # not yet set (copy, pickle): no recursion
        return getattr(self._outputs, name)

    # The mapping and sequence protocol of the ModelOutput the wrapper returns upstream: the keys of the wrapper's
    # output (a ModelOutput keeps the order in which its fields were set), with `logits` where upstream has it: before
    # the first key that comes after it in the order of the fields. Integer and slice indices count in that order, as
    # ModelOutput's do (outputs[0] is the logits of a call without labels); only an access that includes `logits`
    # computes it.
    def keys(self):
        outputs = self._outputs
        present = list(outputs.keys())
        if "logits" in present:
            return present
        fields = [f.name for f in dataclasses.fields(outputs)] if dataclasses.is_dataclass(outputs) else []
        after = fields[fields.index("logits") + 1:] if "logits" in fields else []
        position = next((i for i, name in enumerate(present) if name in after), 0 if not fields else len(present))
        return [*present[:position], "logits", *present[position:]]

    def __getitem__(self, key):
        if isinstance(key, str):
            return self.logits if key == "logits" else self._outputs[key]
        keys = self.keys()
        if isinstance(key, slice):
            return tuple(self[index] for index in range(len(keys))[key])
        index, position = range(len(keys))[key], keys.index("logits")  # IndexError as a tuple raises it
        if index == position:
            return self.logits
        outputs = self._outputs  # by position, as the wrapper's output gives it (ModelOutput: its to_tuple()'s items)
        rest = outputs.to_tuple() if callable(getattr(outputs, "to_tuple", None)) else tuple(outputs[k] for k in outputs)
        return rest[index - 1 if index > position and "logits" not in outputs.keys() else index]

    def __contains__(self, key):  # generate() looks for the cache with `name in outputs`
        return key == "logits" or key in self._outputs

    def __iter__(self):
        return iter(self.keys())

    def __len__(self):
        return len(self.keys())

    def get(self, key, default=None):
        return self[key] if key in self else default

    def values(self):
        return [self[name] for name in self.keys()]

    def items(self):
        return [(name, self[name]) for name in self.keys()]

    def to_tuple(self):
        return self[:]


class _Forward(_owned.Owned):
    """A module's `forward`, replaced on the instance. Holds the module instead of closing over it."""

    def __init__(self, owner):
        self.owner = owner
        self.replaced = vars(owner).get("forward")  # a forward someone else had set on the instance, if any

    def original(self, *args, **kwargs):
        if self.replaced is not None:
            return self.replaced(*args, **kwargs)
        return type(self.owner).forward(self.owner, *args, **kwargs)

    @property
    def __signature__(self):
        return inspect.signature(
            self.replaced if self.replaced is not None else type(self.owner).forward.__get__(self.owner)
        )


class _HeadForward(_Forward):
    """The language-model head: its own forward, except during a hidden-only call of its model in this thread, where
    it keeps its input and computes nothing."""

    def __call__(self, hidden_states, *args, **kwargs):
        if _call.observing is self.owner:  # the first hidden-only call: run, and note what the head returned
            output = self.original(hidden_states, *args, **kwargs)
            _call.observed.append(output)
            return output
        if _call.head is not self.owner:
            return self.original(hidden_states, *args, **kwargs)
        _call.head_call = _HeadCall(self.owner, hidden_states)
        _call.head_calls += 1
        return None


class _HiddenOnlyForward(_Forward):
    """The model: its own forward, with the head switched off for a call that asks for hidden states and has no
    labels."""

    def __init__(self, owner, head):
        super().__init__(owner)
        self.head = head
        self.works = None  # None until the first hidden-only call has run

    def __call__(self, *args, **kwargs):
        return_dict = kwargs.get("return_dict")
        if return_dict is None:  # the wrapper then follows its config
            return_dict = getattr(getattr(self.owner, "config", None), "return_dict", True)
        hidden_only = (
            kwargs.get("output_hidden_states") is True
            and kwargs.get("labels") is None
            and return_dict is not False
            # an interface that already keeps the logits of a few positions only (Gemma 4, MiniCPM-V pass
            # logits_to_keep=1): nothing left to save, and Gemma 4 post-processes its logits (soft-capping)
            and not (isinstance(kwargs.get("logits_to_keep"), int) and kwargs["logits_to_keep"] > 0)
        )
        if not hidden_only or self.works is False or _call.head is not None or _call.observing is not None:
            return self.original(*args, **kwargs)
        if self.works is None:
            return self._observe(args, kwargs)
        _call.head, _call.head_call, _call.head_calls = self.head, None, 0
        try:
            outputs = self.original(*args, **kwargs)
        except Exception as error:
            if _call.head_call is None:
                raise
            raise RuntimeError(
                f"hidden_only: {type(self.owner).__name__} failed without its language-model head, which it ran "
                f"without on its first such call (its configuration or code now post-processes the logits?). "
                f"Changing that after the first call is not supported with hidden_only; leave it out of STARVLA_FAST "
                f"(e.g. STARVLA_FAST=exact,-hidden_only)") from error
        finally:
            head_call, calls = _call.head_call, _call.head_calls
            _call.head, _call.head_call, _call.head_calls = None, None, 0
        if head_call is None:  # the head was not called: nothing was skipped, nothing to add
            return outputs
        if calls > 1 or outputs.get("logits") is not None:
            raise RuntimeError(
                f"hidden_only: {type(self.owner).__name__} no longer returns its head's output as its logits (it did "
                f"on its first such call); that is not supported with hidden_only (STARVLA_FAST=exact,-hidden_only)")
        return HiddenOnlyOutput(outputs, self.head, head_call)

    def _observe(self, args, kwargs):
        """The first hidden-only call runs the default forward, unchanged (no second run, so no cache, buffer, hook
        or random state is touched twice), and watches its head: the head may be skipped from then on if the
        wrapper called it once and returned its result as the logits, unchanged."""
        _call.observing, _call.observed = self.head, []
        try:
            outputs = self.original(*args, **kwargs)
        finally:
            observed, _call.observing, _call.observed = _call.observed, None, None
        if not observed:  # the head did not run: nothing to decide yet
            return outputs
        reason = None
        if len(observed) > 1:
            reason = f"its forward calls the head {len(observed)} times"
        elif not callable(getattr(outputs, "keys", None)) or outputs.get("logits") is not observed[0]:
            reason = "its logits are not its head's output (post-processed, e.g. soft-capped)"
        self.works = reason is None
        if reason is not None:
            print(f"[starVLA.fast] hidden_only: not applicable to {type(self.owner).__name__}: {reason}; the default "
                  f"forward runs", flush=True)
        return outputs


def apply(vlm):
    model = getattr(vlm, "model", None)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        return False
    if isinstance(vars(model).get("forward"), _HiddenOnlyForward):
        return True
    _owned.install(lm_head, "forward", _HeadForward(lm_head))
    _owned.install(model, "forward", _HiddenOnlyForward(model, lm_head))
    return True
