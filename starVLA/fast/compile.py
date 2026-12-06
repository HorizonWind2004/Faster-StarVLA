"""Regional torch.compile of the backbone's decoder layers and vision blocks, and of the action head's blocks, for training.

Measured on Qwen3-VL-4B: at the training shape (16 x 205 tokens) one forward + backward of the 36 decoder layers runs about 10,000 small GPU
ops: per layer and direction a handful of matrix products and dozens of elementwise ops (RMSNorm in fp32, rotary
embedding, SiLU gating, casts, broadcasts). The matrix products take a third of the time; the rest is the latency of
launching the small ops one by one. Compiling each layer's forward with Inductor fuses the elementwise chains of the
forward and of the backward into a few kernels each.

Only gradient-enabled calls use the compiled forward; evaluation (inference_mode / no_grad) keeps the eager one, so
nothing is compiled when the trainer's periodic evaluation first runs. Module structure and parameter names are
unchanged: the layer's class gets a dispatcher once (starVLA/fast/_dispatch.py) and the layer a state, so copies,
pickled copies and DataParallel replicas of a layer run on themselves. Each method is compiled as one graph
(fullgraph): a method Dynamo cannot trace in one graph stays eager, from the start of the call.
"""
import gc
import inspect
import threading
import weakref

import torch
import torch._dynamo

from starVLA.fast import _dispatch

_gc = {"layers": 0, "calls": 0, "frozen": False, "wanted": False}
_FREEZE_AFTER_STEPS = 4  # training forwards before the freeze


def _raise_cache_limits(entries):
    import torch._dynamo

    # one cache entry per layer instance (or per specialisation) on a shared code object
    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(torch._dynamo.config, name):
            setattr(torch._dynamo.config, name, max(getattr(torch._dynamo.config, name), 4 * entries))
    _gc["layers"] += entries


# Inductor settings, applied to the compiled code of these paths only (forward and backward):
#   fallback_random: random operations (dropout) use eager's kernels and generator. Otherwise compiled dropout draws
#     its masks from Inductor's own random stream, so a compiled step uses other masks than the default and leaves the
#     generator in another state. Every compiled path gets it: a language model or vision tower configured with
#     attention / hidden dropout has random operations as well (the default recipes have none there, and the option
#     changes nothing in a graph without random operations).
#   triton.coalesce_tiling_analysis off (action heads): the analysis does not support dynamic shapes (Inductor's own
#     note) and intermittently failed on a DiT block (a sympy assertion: sympy decides is_constant at random sample
#     points).
RANDOM_OPTIONS = {"fallback_random": True}
HEAD_OPTIONS = dict(RANDOM_OPTIONS)
# Older compilers do not have this optional tiling pass (or its switch).
if "triton.coalesce_tiling_analysis" in torch._inductor.list_options():
    HEAD_OPTIONS["triton.coalesce_tiling_analysis"] = False


_compiled = {}  # (function, dynamic, options) -> torch.compile of it: one per method, shared by its instances


def _compiled_function(function, dynamic, options):
    key = (function, dynamic, tuple(sorted((options or {}).items())))
    if key not in _compiled:
        # fullgraph: the whole method is one graph, compiled before any of it runs. A method Dynamo cannot trace in one
        # graph fails to compile here instead of running part of itself compiled (random operations included) and
        # failing later: falling back to the eager method then runs the call once, from its start.
        _compiled[key] = torch.compile(function, dynamic=dynamic, fullgraph=True,
                                       **({"options": options} if options else {}))
    return _compiled[key]


def _run(state, compiled, eager, kind, args, kwargs):
    """A training call through `compiled`, or through `eager` where the compiler cannot handle it.

    Only the compiler's own errors lead to the eager method (with fullgraph they are raised before the compiled code
    runs): on the first call that stays for good (and for the layers of the same structure in the same model: Qwen3.5's
    linear-attention layers); after compiled calls have worked, for that call (a new specialisation that cannot be
    compiled). If the eager method fails as well, its error is the call's own (a wrong input) and propagates as it
    would without the path, and nothing is recorded. Any other exception propagates unchanged."""
    try:
        out = compiled(*args, **kwargs)
    except torch._dynamo.exc.TorchDynamoException as error:
        out = eager(*args, **kwargs)
        if state.works is None:
            state.works = False
            if kind is not None:
                state.failed.add(kind)
        if not state.reported:
            state.reported = True
            print(f"[starVLA.fast] compile: {'a layer could not be compiled and runs' if state.works is False else 'a call of a compiled layer could not be compiled and ran'} "
                  f"as before ({type(error).__name__}: {str(error)[:200]})", flush=True)
        return out
    state.works = True
    if _gc["wanted"] and not _gc["frozen"]:
        _freeze_compiler_objects()
    return out


class _Compiled:
    """The state of one compiled method of one instance (see starVLA/fast/_dispatch.py): compiled for calls with
    gradients, the original method otherwise. It holds no module: the dispatcher hands it the instance, so copies,
    pickled copies and DataParallel replicas of the module run on themselves."""

    def __init__(self, cls, name, dynamic, options, failed, kind, gate=None):
        self.cls, self.name, self.dynamic, self.options = cls, name, dynamic, options
        self.gate = gate  # a Gate that must be open before the compiled method is used (openpi_compile), or None
        # the structures that failed to compile, shared by the layers compiled together (one model's layer list)
        self.failed, self.kind = failed, kind
        self.works = None  # None until the first compiled call has returned
        self.reported = False

    def __call__(self, call, owner, args, kwargs):
        if not torch.is_grad_enabled() or self.works is False:
            return call(*args, **kwargs)
        if self.gate is not None and not self.gate.allows(owner):
            self.gate.waiting()
            return call(*args, **kwargs)
        if self.works is None and self.kind in self.failed:
            self.works = False
            return call(*args, **kwargs)
        original = _dispatch.original(self.cls, self.name)
        compiled = _compiled_function(original, self.dynamic, self.options)
        return _run(self, lambda *a, **k: compiled(owner, *a, **k), call, self.kind, args, kwargs)

    def __getstate__(self):
        return {**vars(self), "works": None, "reported": False}

    def __setstate__(self, state):  # a copy, or an unpickled model (also in a new process): one more compiled layer
        vars(self).update(state)
        _dispatch.ensure_installed(self.cls, self.name, _TAG)
        _raise_cache_limits(1)


class _CompiledCallable:
    """compile for training calls of any callable (not installed on a module; used by tests and helpers)."""

    def __init__(self, eager, dynamic, options=None, failed=None):
        self.eager, self.dynamic, self.options = eager, dynamic, options
        self.failed = set() if failed is None else failed
        self.kind = _kind(getattr(eager, "__self__", None))
        self.works, self.reported = None, False
        self.compiled = torch.compile(eager, dynamic=dynamic, fullgraph=True, **({"options": options} if options else {}))

    def __call__(self, *args, **kwargs):
        if not torch.is_grad_enabled() or self.works is False:
            return self.eager(*args, **kwargs)
        if self.works is None and self.kind in self.failed:
            self.works = False
            return self.eager(*args, **kwargs)
        return _run(self, self.compiled, self.eager, self.kind, args, kwargs)


def _compiled_for_training(eager, dynamic, options=None, failed=None):
    return _CompiledCallable(eager, dynamic, options, failed)


def _kind(owner):
    """A layer's class and the classes of its children (Qwen3.5's decoder layers are one class with either linear or
    full attention inside); None for anything but a module."""
    if not isinstance(owner, torch.nn.Module):
        return None
    return (type(owner), tuple(type(child) for child in owner.children()))


_TAG = "compiled"


class Gate:
    """Whether compiled methods that change what an optimizer sees may run yet (openpi_compile: until the trainer's
    engine hook has seen a DeepSpeed engine, they run eager). Holds no module."""

    def __init__(self, path, reason):
        self.path, self.reason, self.reported = path, reason, False
        self.owners = weakref.WeakSet()  # the modules the engine hook saw in a fitting engine

    def admit(self, owners):
        self.owners.update(owners)

    def allows(self, owner):
        return owner in self.owners

    @property
    def open(self):
        return len(self.owners) > 0

    def __reduce__(self):
        # a deep copy or a pickled model is not attached to the engine that opened this gate: its own starts closed
        # (one per copy, shared by its layers); its trainer's engine hook opens it. A shallow copy shares the gate but
        # is another object, which the gate has not admitted
        return (Gate, (self.path, self.reason))

    def waiting(self):
        if not self.reported:
            self.reported = True
            print(f"[starVLA.fast] {self.path}: {self.reason}; the layers run eager until then", flush=True)


class _ThreadCollector(threading.local):
    """Transformers >= 5 records `output_hidden_states` / `output_attentions` with forward hooks on the layers and their
    attention modules, which read the active collector from a ContextVar. Dynamo cannot trace ContextVar.get, so
    every compiled layer would fail as one graph (fullgraph) and run eagerly. This holds the same value per thread, in
    a form Dynamo traces and guards on (an instance attribute of a threading.local, see monkey_patch._VisionForward):
    set() returns the previous value as the token and reset() restores it, as ContextVar does for the strictly nested
    set/reset of transformers' capture_outputs. Installed in place of transformers' `_active_collector` the first time
    a layer is compiled; transformers' own compile mode (its global variable while Dynamo traces a whole model) is
    covered too, as a whole-model trace sees the same thread-local value."""

    def __init__(self, replaced=None):
        self.value = _UNSET
        self.replaced = replaced

    def get(self):
        if self.value is _UNSET:  # nothing set in this thread since the replacement: a forward that started before
            # it (another thread) is still recording in the replaced variable (then a compiled layer of that forward
            # cannot trace this read and runs eager, once)
            return None if self.replaced is None else self.replaced.get()
        return self.value

    def set(self, value):
        token, self.value = self.value, value
        return (token,)

    def reset(self, token):
        if token is not None and not isinstance(token, tuple) and self.replaced is not None:
            self.replaced.reset(token)  # a forward that started before the replacement ends there
            return
        self.value = None if token is None else token[0]


_UNSET = object()


def _traceable_output_capture():
    """True when compiled layers can record outputs as upstream: transformers 4.x (the layers return them), or
    transformers 5's collector as verified (a CompileableContextVar with get / set / reset), which is replaced by a
    _ThreadCollector. Any other collector (another transformers version): False, after one warning; the compile paths
    then decline."""
    try:
        from transformers.utils import output_capturing
    except ImportError:
        from starVLA.fast import _versions

        try:
            _versions.collector_contract()
            return True
        except Exception:
            output_capturing = None
    current = getattr(output_capturing, "_active_collector", None)
    if isinstance(current, _ThreadCollector):
        return True
    if (type(current).__name__ != "CompileableContextVar"
            or not all(callable(getattr(current, m, None)) for m in ("get", "set", "reset"))):
        if not _gc.get("collector_reported"):
            _gc["collector_reported"] = True
            print("[starVLA.fast] compile: transformers' output collector is not the one these paths were verified "
                  f"with ({type(current).__name__}); the layers run as upstream", flush=True)
        return False
    output_capturing._active_collector = _ThreadCollector(current)
    return True


def _compile_forwards(layers, dynamic, options=None, gate=None):
    _raise_cache_limits(len(layers))
    failed = set()
    for layer in layers:
        cls = _dispatch._definition(type(layer), "forward")
        _dispatch.install(layer, "forward", _TAG,
                          _Compiled(cls, "forward", dynamic, options, failed, _kind(layer), gate))


def compiled(owner, name="forward"):
    """The compile state of `owner.<name>`, or None."""
    return _dispatch.state(owner, name, _TAG)


def uncompile(owner, name):
    """Undo `_compile_forwards` / `compile_method` for `owner.<name>`; True if there was something to undo."""
    return _dispatch.remove(owner, name, _TAG)


def compile_method(owner, name, variants, dynamic=True, options=RANDOM_OPTIONS, gate=None):
    """Compile `owner.<name>` for training calls: a method that Dynamo specialises on a Python argument (a layer
    index), `variants` times."""
    _raise_cache_limits(variants)
    cls = _dispatch._definition(type(owner), name)
    _dispatch.install(owner, name, _TAG, _Compiled(cls, name, dynamic, options, set(), _kind(owner), gate))


def apply_gc_freeze(framework):
    """gc_freeze (by name only): once compiled layers have run a few training calls, gc.freeze(). It removes the 1-2 s
    full-collection pauses that the compiler's long-lived objects cause (round 8: 463 -> 437 ms per step on QwenOFT
    with compiled layers), but it is process-wide: every object alive at that moment, the model included, is never
    collected afterwards (a deleted model stays in memory until gc.unfreeze()). Not part of any level for that
    reason; select it by name for a process that trains one model."""
    _gc["wanted"] = True
    return True


def _freeze_compiler_objects():
    """Compiling leaves millions of long-lived Python objects behind (FX graphs, guards, the symbolic-shape
    environment). Every full garbage collection then walks all of them: 1-2 s pauses in single training steps,
    at fixed step numbers. Once the graphs exist (a few steps in; forward and backward are both compiled within the
    first step), move everything allocated so far to the permanent generation, which the collector does not scan.
    Only with gc_freeze selected by name (see apply_gc_freeze)."""
    _gc["calls"] += 1
    if _gc["calls"] >= _FREEZE_AFTER_STEPS * max(_gc["layers"], 1):
        gc.collect()
        gc.freeze()
        _gc["frozen"] = True
        print("[starVLA.fast] gc_freeze: gc.freeze() moved the objects alive now (the compiler's and the model's) out "
              "of the garbage collector's reach, against its pauses; a model deleted later stays in memory until "
              "gc.unfreeze() is called", flush=True)


def _modules(vlm, path):
    target = vlm
    for name in path.split("."):
        target = getattr(target, name, None)
        if target is None:
            return None
    return target


def _apply(vlm, paths, dynamic=True, prepare=None):
    """Compile the layers at the first of `paths` (dotted attribute paths from the interface) that exists."""
    from starVLA.fast import attention_implementation

    for path in paths:
        layers = _modules(vlm, path)
        if isinstance(layers, torch.nn.ModuleList) and len(layers):
            break
    else:
        return False
    # Dynamo cannot trace the flash-attn extension call: those layers stay eager
    owner = _modules(vlm, path.rsplit(".", 1)[0])
    if attention_implementation(owner, getattr(vlm, "model", None)) == "flash_attention_2":
        return False
    if not _traceable_output_capture():
        return False
    if not getattr(layers, "_starvla_compiled", False):
        _compile_forwards(layers, dynamic, RANDOM_OPTIONS)
        _no_training_cache(owner)
        if prepare is not None:
            prepare(layers, owner, path, vlm)
        layers._starvla_compiled = True
    return True


def _no_training_cache(model):
    """A language model (Qwen3.5, Gemma 4) builds a cache in every forward unless it is given
    use_cache=False, and the config defaults it to True, training included. Each compiled layer then guards on the
    state of its own cache layer (initialized or not, its device), which differs between the layers and between the
    calls of one step: Dynamo recompiled the layers more than a hundred times, about 40 s each, before the first
    training step ended (Qwen3.5-0.8B, B300). Gemma 4's language model gets such a cache as well. Training
    forwards here that are not given a cache get use_cache=False: nothing reads the cache of a training step, and the
    layers compute the same values without it (Gemma 4 shares keys and values between layers through its own
    shared_kv_states, not the cache). Language models under transformers 5 and any with linear-attention layers;
    the pinned 4.57 families keep their measured behaviour."""
    try:
        from transformers.utils import output_capturing
        collector_api = hasattr(output_capturing, "_active_collector")
    except ImportError:
        collector_api = False

    layer_types = getattr(getattr(model, "config", None), "layer_types", None) or ()
    hybrid = "linear_attention" in layer_types
    if not (hybrid or collector_api) or not callable(getattr(model, "forward", None)) \
            or "use_cache" not in inspect.signature(model.forward).parameters or \
            _dispatch.state(model, "forward", "no_training_cache") is not None:
        return
    _dispatch.install(model, "forward", "no_training_cache", _no_cache)


def _no_cache(call, owner, args, kwargs):
    """State of a language model's forward (see _dispatch): training forwards that are not given a cache get
    use_cache=False (the multimodal model passes its config default, True, explicitly)."""
    if torch.is_grad_enabled() and kwargs.get("cache") is None and kwargs.get("past_key_values") is None:
        kwargs = {**kwargs, "use_cache": False}
    return call(*args, **kwargs)


def _linear_attention(vlm):
    config = getattr(getattr(vlm, "model", None), "config", None)
    for cfg in (config, getattr(config, "text_config", None)):
        if "linear_attention" in (getattr(cfg, "layer_types", None) or ()):
            return True
    return False


def apply_lm(vlm):
    """Compile the decoder layers of the backbone's language model: `model.model.language_model.layers` in the
    Qwen-VL (Qwen3.5 included), Gemma 4 and MiniCPM-V (transformers 5) families; the other places are where other
    Hugging Face multimodal wrappers keep them. A layer Dynamo cannot trace (e.g. a linear-attention kernel of an
    extension) stays eager on its own; the others are compiled.

    Not applied to a language model with linear-attention layers (Qwen3.5: three Gated DeltaNet layers per full
    attention layer, run by the flash-linear-attention Triton kernels). Compiling it cost Qwen3.5-0.8B + OFT a first
    step of 934 s and was still slower once warm, 461 ms per step against 329 ms with the same paths and this one left
    out (B300, two GPUs, session 14); with the GR00T head the first step outlasted NCCL's 600 s timeout."""
    if _linear_attention(vlm):
        return False
    return _apply(vlm, _LM_PATHS, prepare=_causal_mask_for_none)


_LM_PATHS = ("model.model.language_model.layers", "model.language_model.model.layers",
             "model.language_model.layers",
             "model.llm.model.layers",  # MiniCPM-V with its own (remote) code
             "model.language_model.model.encoder.layers")  # Florence-2: starVLA runs the encoder only


class _Explicit(threading.local):
    """Training forwards of compiled language models in progress in this thread (the mask builder below is called
    by transformers without the model, so this is how it knows; per thread, so a forward in another thread, of
    another model, is not affected). An instance attribute: Dynamo would read a class attribute from the class."""

    def __init__(self):
        self.depth = 0


_explicit = _Explicit()


def _causal_mask_for_none(layers, owner, path, vlm=None):
    """A causal language model under SDPA gets no mask (None) for a batch without padding: transformers then lets the
    kernel apply causality itself (is_causal). The compiled layers are specialised on a mask tensor, and the first
    batch of equal lengths compiled every layer again (Gemma 4 + PI at batch 4: step 161, nine graphs, 19 s, in the
    middle of training). During the language model's training forwards transformers' own builder is told that the
    mask cannot be skipped (masking_utils._ignore_causal_mask_sdpa), so such a batch gets the causal mask it builds
    for any other batch, with the same layout: the same attention through another kernel. A mask made outside the
    builder did not do: Dynamo also guards on the layout of the mask's base tensor. The setting holds for the whole
    forward of the interface's model: Gemma 4's multimodal model builds the masks before it calls its language model.
    Not for an encoder (Florence-2's), whose layers get no causal mask."""
    from transformers import masking_utils

    top = getattr(vlm, "model", None)
    owner = top if isinstance(top, torch.nn.Module) else owner
    if path.endswith("encoder.layers") or not hasattr(masking_utils, "_ignore_causal_mask_sdpa") \
            or not callable(getattr(owner, "forward", None)) \
            or _dispatch.state(owner, "forward", "explicit_mask") is not None:
        return
    original = masking_utils._ignore_causal_mask_sdpa
    if not getattr(original, "_starvla_explicit_mask", False):
        def ignore_causal_mask_sdpa(*args, **kwargs):
            return False if _explicit.depth else original(*args, **kwargs)

        ignore_causal_mask_sdpa._starvla_original = original
        ignore_causal_mask_sdpa._starvla_explicit_mask = True
        masking_utils._ignore_causal_mask_sdpa = ignore_causal_mask_sdpa
    _dispatch.install(owner, "forward", "explicit_mask", _explicit_mask)


def _explicit_mask(call, owner, args, kwargs):
    """State of the interface's model forward (see _dispatch): during its training forwards transformers' mask builder
    may not skip the causal mask (a counter per thread)."""
    if not torch.is_grad_enabled():
        return call(*args, **kwargs)
    _explicit.depth += 1
    try:
        return call(*args, **kwargs)
    finally:
        _explicit.depth -= 1


def apply_vision(vlm):
    """Compile the blocks of the backbone's vision tower: `model.model.visual.blocks` in the Qwen-VL family (meant to
    be used with vision_attn, whose per-layer code has no host reads), the encoder layers of a SigLIP / CLIP style
    tower elsewhere. Not a tower whose attention reads the chunk lengths to the host in every layer and runs one call
    per chunk (MiniCPM-V 4.6 off flash-attention): every layer would break the graph there, and MiniCPM-RobotManip
    ran 1,693 against 1,548 ms per step with it."""
    from starVLA.fast.attention import _per_chunk

    model = getattr(vlm, "model", None)
    if isinstance(model, torch.nn.Module) and _per_chunk(model):
        return False
    return _apply(vlm, ("model.model.visual.blocks", "model.model.vision_tower.vision_model.encoder.layers",
                        "model.vision_tower.vision_model.encoder.layers",
                        "model.model.vision_tower.encoder.layers",  # Gemma 4, MiniCPM-V 4.6 / 4.7 (transformers 5)
                        "model.vpm.encoder.layers",  # MiniCPM-V with its own (remote) code
                        "model.vision_tower.blocks"))  # Florence-2's DaViT: one entry per stage


def apply_world_model(backbone):
    """Compile the transformer blocks of a video world model used as the backbone (`transformer.blocks` in the Wan
    and Cosmos-Predict2 interfaces). Hidden states are read by hooks on the blocks, which stay outside the compiled
    forward."""
    return _apply(backbone, ("transformer.blocks", "transformer.transformer_blocks"))


def apply_head(framework):
    """Compile the transformer blocks of the action head: starVLA's cross-attention DiT (and the self-attention
    transformer some heads put in front of it), and the residual blocks of the adapter head. A head works on a few
    dozen action tokens per sample, so apart from the projections of the conditioning its time is the latency of
    many small operations."""
    kinds = []
    try:
        from starVLA.model.modules.action_model.flow_matching_head.cross_attention_dit import DiT, SelfAttentionTransformer

        kinds += [(DiT, "transformer_blocks"), (SelfAttentionTransformer, "transformer_blocks")]
    except ImportError:
        pass
    try:
        from starVLA.model.modules.action_model.VLA_AdapterHeader import MLPResNet

        kinds.append((MLPResNet, "mlp_resnet_blocks"))
    except ImportError:
        pass
    if not _traceable_output_capture():
        return False
    found = False
    for module in framework.modules():
        for kind, name in kinds:
            blocks = getattr(module, name, None) if isinstance(module, kind) else None
            if blocks is not None and len(blocks):
                if not getattr(blocks, "_starvla_compiled", False):
                    _compile_forwards(blocks, dynamic=True, options=HEAD_OPTIONS)
                    blocks._starvla_compiled = True
                found = True
    return found
