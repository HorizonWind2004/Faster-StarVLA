"""Regional torch.compile of the backbone's decoder layers and vision blocks, and of the action head's blocks, for training.

Measured on Qwen3-VL-4B: at the training shape (16 x 205 tokens) one forward + backward of the 36 decoder layers runs about 10,000 small GPU
ops: per layer and direction a handful of matrix products and dozens of elementwise ops (RMSNorm in fp32, rotary
embedding, SiLU gating, casts, broadcasts). The matrix products take a third of the time; the rest is the latency of
launching the small ops one by one. Compiling each layer's forward with Inductor fuses the elementwise chains of the
forward and of the backward into a few kernels each.

Only gradient-enabled calls use the compiled forward; evaluation (inference_mode / no_grad) keeps the eager one, so
nothing is compiled when the trainer's periodic evaluation first runs. Module structure and parameter names are
unchanged (the layer's `forward` attribute is replaced, the layer is not wrapped).
"""
import gc
import inspect
import threading

import torch
import torch._dynamo

from starVLA.fast import _owned

_gc = {"layers": 0, "calls": 0, "frozen": False, "reported": False}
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
HEAD_OPTIONS = {**RANDOM_OPTIONS, "triton.coalesce_tiling_analysis": False}


class _CompiledForTraining(_owned.Owned):
    """`owner.<name>` replaced on the instance: compiled for calls with gradients, the method itself otherwise.

    It holds the module and the method's name, not a bound method or a closure: a deep copy of the module gets a
    wrapper that calls the copy, and the module stays picklable. The compiled callable is a cache: it is not copied or
    pickled, and a copy compiles its own on its first training call. Any other callable (`eager` that is not the
    class's method of a module) is kept as it is."""

    def __init__(self, eager, dynamic, options=None, failed=None):
        owner, name = getattr(eager, "__self__", None), getattr(eager, "__name__", None)
        method = isinstance(owner, torch.nn.Module) and getattr(type(owner), name, None) is getattr(eager, "__func__", 0)
        self.owner, self.name = (owner, name) if method else (None, None)
        self.fixed = None if method else eager  # anything else: called as it is
        self.dynamic, self.options = dynamic, options
        self.kind = _kind(eager)  # layers of one structure: once one fails to compile, the others are not tried
        # the structures that failed to compile, shared by the layers compiled together (one model's layer list), not
        # by the process: another model, or a later input, is not affected by one failure
        self.failed = set() if failed is None else failed
        self.works = None  # None until the first compiled call has returned
        self._bind()
        self.compiled = self._compile()

    def _bind(self):
        self.eager = self.fixed if self.fixed is not None else getattr(type(self.owner), self.name).__get__(self.owner)

    @property
    def __signature__(self):  # the replaced method's parameters, for callers that inspect them
        return inspect.signature(self.eager)

    def _compile(self):
        return torch.compile(self.eager, dynamic=self.dynamic, **({"options": self.options} if self.options else {}))

    def __getstate__(self):  # deepcopy and pickle: the module (rebound by deepcopy's memo), not what was built from it
        state = dict(vars(self))
        del state["eager"], state["compiled"]
        state["works"] = None
        return state

    def __setstate__(self, state):
        vars(self).update(state)
        self._bind()
        self.compiled = None  # compiled again on the first training call of the copy
        if self.owner is not None:  # one more compiled layer in this process (its cache entry, the freeze warm-up)
            _raise_cache_limits(1)

    def _rebound(self):  # a shallow copy of the module: its own bound method, compiled anew
        self.works = None
        self._bind()
        self.compiled = None

    def __call__(self, *args, **kwargs):
        if not torch.is_grad_enabled() or self.works is False:
            return self.eager(*args, **kwargs)
        if self.works is None and self.kind in self.failed:
            self.works = False
            return self.eager(*args, **kwargs)
        if self.compiled is None:
            self.compiled = self._compile()
        try:
            out = self.compiled(*args, **kwargs)
        except torch._dynamo.exc.TorchDynamoException as error:
            # Only the compiler's own errors (tracing, Inductor: raised before the compiled code runs) lead to the
            # eager forward; any other exception is the call's, and propagates as it would without the path.
            if self.works:  # it has worked before: this is the caller's error
                raise
            out = self.eager(*args, **kwargs)  # an error here (the input's, e.g. a wrong shape) propagates; no record
            self.works = False  # a module the compiler cannot handle stays eager
            if self.kind is not None:  # and so do the layers of the same structure (Qwen3.5: linear-attention layers)
                if not self.failed:
                    print(f"[starVLA.fast] compile: a layer could not be compiled and runs as before "
                          f"({type(error).__name__}: {str(error)[:200]})", flush=True)
                self.failed.add(self.kind)
            return out
        self.works = True
        if not _gc["frozen"]:
            _freeze_compiler_objects()
        return out


def _compiled_for_training(eager, dynamic, options=None, failed=None):
    return _CompiledForTraining(eager, dynamic, options, failed)


def _kind(method):
    """A layer's class and the classes of its children (Qwen3.5's decoder layers are one class with either linear or
    full attention inside); None for anything but a module's method."""
    owner = getattr(method, "__self__", None)
    if not isinstance(owner, torch.nn.Module):
        return None
    return (type(owner), tuple(type(child) for child in owner.children()))


def _compile_forwards(layers, dynamic, options=None):
    _raise_cache_limits(len(layers))
    failed = set()
    for layer in layers:
        _owned.install(layer, "forward", _compiled_for_training(layer.forward, dynamic, options, failed))


def uncompile(owner, name):
    """Undo `_compile_forwards` / `compile_method` for `owner.<name>`; True if there was something to undo."""
    current = vars(owner).get(name)
    if not isinstance(current, _CompiledForTraining):
        return False
    if current.fixed is not None:  # a callable that was on the instance before
        vars(owner)[name] = current.fixed
    else:
        del vars(owner)[name]
    return True


def compile_method(owner, name, variants, dynamic=True, options=RANDOM_OPTIONS):
    """Compile `owner.<name>` for training calls: a method that Dynamo specialises on a Python argument (a layer
    index), `variants` times."""
    _raise_cache_limits(variants)
    _owned.install(owner, name, _compiled_for_training(getattr(owner, name), dynamic, options))


def _freeze_compiler_objects():
    """Compiling leaves millions of long-lived Python objects behind (FX graphs, guards, the symbolic-shape
    environment). Every full garbage collection then walks all of them: 1-2 s pauses in single training steps,
    at fixed step numbers. Once the graphs exist (a few steps in; forward and backward are both compiled within the
    first step), move everything allocated so far to the permanent generation, which the collector does not scan.

    Process-wide, once: everything alive at that moment, the model included, is never collected afterwards. A process
    that trains one model does not notice; one that deletes a compiled model to build another keeps the first in
    memory unless it calls gc.unfreeze() (the log line says so)."""
    _gc["calls"] += 1
    if _gc["calls"] >= _FREEZE_AFTER_STEPS * max(_gc["layers"], 1):
        gc.collect()
        gc.freeze()
        _gc["frozen"] = True
        print("[starVLA.fast] compile: gc.freeze() moved the objects alive now (the compiler's and the model's) out of "
              "the garbage collector's reach, against its pauses; a model deleted later stays in memory until "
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
    import transformers

    layer_types = getattr(getattr(model, "config", None), "layer_types", None) or ()
    hybrid = "linear_attention" in layer_types
    if not (hybrid or int(transformers.__version__.split(".")[0]) >= 5) or not callable(getattr(model, "forward", None)) \
            or "use_cache" not in inspect.signature(model.forward).parameters or \
            getattr(model.forward, "_starvla_no_cache", False):
        return
    _owned.install(model, "forward", _NoTrainingCache(model))


class _OnInstance(_owned.Owned):
    """A module's `forward`, replaced on the instance by a module-level object that holds the module (not a closure
    over it or over its bound forward): a deep copy of the module gets one that calls the copy, and the module stays
    picklable."""

    def __init__(self, owner):
        self.owner = owner
        self.replaced = vars(owner).get("forward")  # a forward someone else had set on the instance, if any

    def original(self, *args, **kwargs):
        if self.replaced is not None:
            return self.replaced(*args, **kwargs)
        return type(self.owner).forward(self.owner, *args, **kwargs)

    @property
    def __signature__(self):  # generate() inspects the forward's parameters to decide which inputs to build
        return inspect.signature(
            self.replaced if self.replaced is not None else type(self.owner).forward.__get__(self.owner)
        )


class _NoTrainingCache(_OnInstance):
    _starvla_no_cache = True

    def __call__(self, *args, **kwargs):
        if torch.is_grad_enabled() and kwargs.get("cache") is None and kwargs.get("past_key_values") is None:
            kwargs["use_cache"] = False  # the multimodal model passes its config default (True) explicitly
        return self.original(*args, **kwargs)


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
    another model, is not affected)."""

    depth = 0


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
            or not callable(getattr(owner, "forward", None)) or getattr(owner.forward, "_starvla_explicit_mask", False):
        return
    original = masking_utils._ignore_causal_mask_sdpa
    if not getattr(original, "_starvla_explicit_mask", False):
        def ignore_causal_mask_sdpa(*args, **kwargs):
            return False if _explicit.depth else original(*args, **kwargs)

        ignore_causal_mask_sdpa._starvla_explicit_mask = True
        masking_utils._ignore_causal_mask_sdpa = ignore_causal_mask_sdpa
    _owned.install(owner, "forward", _ExplicitMask(owner))


class _ExplicitMask(_OnInstance):
    """The interface's model: during its training forwards transformers' mask builder may not skip the causal mask."""

    _starvla_explicit_mask = True

    def __call__(self, *args, **kwargs):
        if not torch.is_grad_enabled():
            return self.original(*args, **kwargs)
        _explicit.depth += 1
        try:
            return self.original(*args, **kwargs)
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
