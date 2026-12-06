"""Fast paths for the OpenPI frameworks (PI0, PI05). They do not use a `get_vlm_model` backbone, so each of these is
a framework-hook path that recognises them by what it patches.

worker_examples: the framework's `_prepare_examples` (every view resized and padded to the model's resolution and
scaled, missing views filled in, state and actions padded: CPU work on the batch as the data set returns it) runs in
the data-loader workers, on a stand-in for the framework that has its settings and methods but no model. `apply`
checks once that the stand-in returns exactly what the framework returns. In the training process the framework
gets the worker's tensors for a batch whose images, prompts, states and actions are the objects the worker saw;
any other call (inference, an edited batch) is prepared as before. Bitwise identical.

unused_views: these models take a fixed set of camera views (base, left wrist, right wrist). A dataset with fewer
cameras gets an all-black image for each missing view; the image still goes through the vision tower and its 256
tokens stay in the sequence, masked out of every attention (30% of the tokens of a LIBERO sample, which has two
cameras). When a view is inactive for the whole batch, it is left out instead. No token that is left attends to a
masked token, and position ids count active tokens only (cumsum of the padding mask), so the outputs at the
remaining positions are the same function of the same operands. The sequence is shorter, so sums run in a different
order: results differ in rounding.

openpi_one_pass: the camera views of a batch go through the SigLIP tower in one call instead of one call per view.
The same images through the same layers; a larger batch per kernel, so results can differ in rounding.

openpi_sdpa: the SigLIP tower and the joint PaliGemma / action-expert layers compute attention as matmul, softmax
in fp32, matmul, which materialises a [batch, heads, tokens, tokens] weight tensor twice per layer.
`scaled_dot_product_attention` computes the same attention (same mask, same scale) in one fused kernel. The softmax
then runs in the activations' dtype instead of fp32, so results differ in rounding. The attention modules of the
framework are marked; the modeling modules' eager function dispatches on that mark (per module, not per call).

openpi_compile: Inductor compiles the SigLIP encoder layers and the framework's joint layer function (one graph per
layer index) for training calls, as compile_lm / compile_vision do for the Qwen backbones. Same operations, fused
kernels: results differ in rounding. Under DeepSpeed only (see compile_layers).
"""
import os
import threading

import torch
from starVLA.fast import _dispatch

# ---------------------------------------------------------------------------------------------- worker_examples
# The implementation is `prepare_examples_in_workers` in starVLA/dataloader/worker_prep.py (described there); these
# are its entries in the fast-path registry.
from starVLA.dataloader import worker_prep as _worker_prep
from starVLA.dataloader.worker_prep import example_stats as stats  # noqa: F401


def worker_examples(framework):
    """Framework hook: check that workers can run this framework's `_prepare_examples`, and let it return theirs."""
    return _worker_prep.prepare_examples_in_workers(framework)


def collate(cfg, collate_fn):
    """Data hook: the collate function for the workers; `collate_fn` itself when no framework was set up, or when
    this DataLoader is for another model."""
    return _worker_prep.examples_collate(cfg, collate_fn)


# ---------------------------------------------------------------------------------------------- openpi_one_pass


class _Views(threading.local):
    """The views embedded together for the embed_prefix call in progress in this thread: (VLM, {id(view): its
    embedding}) entries, innermost call last. Read by the VLM's embed_image during that call only."""

    def __init__(self):
        self.stack = []


_views = _Views()


def _together(call, framework, args, kwargs):
    """State of the framework's embed_prefix (see starVLA/fast/_dispatch.py): the views of the call go through the
    vision tower in one call; embed_prefix (the framework's own, unchanged) then gets each view's part from the VLM's
    embed_image. Nothing is set on the framework or the VLM: concurrent calls, copies and replicas each use their own.
    Calls it cannot serve that way (a single view, views of different shapes, an embed_image set on the VLM instance)
    run as before, without embedding anything first."""
    vlm = getattr(framework, "vlm", None)
    if (kwargs or len(args) != 4 or vlm is None or "embed_image" in vars(vlm)
            or _dispatch.state(vlm, "embed_image", "one_pass") is None):
        return call(*args, **kwargs)
    images, img_masks, lang_tokens, lang_masks = args
    images = list(images)
    if len(images) < 2 or any(image.shape != images[0].shape for image in images):
        return call(images, img_masks, lang_tokens, lang_masks)
    together = vlm.embed_image(torch.cat(images)).split(images[0].shape[0])
    _views.stack.append((vlm, {id(image): part for image, part in zip(images, together)}))
    try:
        return call(images, img_masks, lang_tokens, lang_masks)
    finally:
        _views.stack.pop()


def _from_views(call, vlm, args, kwargs):
    """State of the VLM's embed_image: a view the embed_prefix call in progress (this thread, this VLM) embedded
    already is answered from there; anything else is embedded as before."""
    if _views.stack and len(args) == 1 and not kwargs:
        owner, embedded = _views.stack[-1]
        if owner is vlm and id(args[0]) in embedded:
            return embedded[id(args[0])]
    return call(*args, **kwargs)


def _class_method(framework, name):
    """True if `name` is the framework's class method (not something set on the instance, which the class-level
    dispatch would not see)."""
    return callable(getattr(framework, name, None)) and name not in vars(framework)


def one_pass(framework):
    vlm = getattr(framework, "vlm", None)
    if not _class_method(framework, "embed_prefix") or vlm is None or not _class_method(vlm, "embed_image"):
        return False
    from starVLA.fast import _versions

    if not (_versions.positional_contract("openpi_one_pass", framework.embed_prefix, 4)
            and _versions.positional_contract("openpi_one_pass", vlm.embed_image, 1)):
        return False
    _dispatch.install(vlm, "embed_image", "one_pass", _from_views)
    if _dispatch.state(framework, "embed_prefix", "one_pass") is None:
        _dispatch.install(framework, "embed_prefix", "one_pass", _together)
    return True


# ---------------------------------------------------------------------------------------------- unused_views


def _used(call, framework, args, kwargs):
    """State of the framework's embed_prefix: views that no sample of the batch has are left out."""
    if kwargs or len(args) != 4:
        return call(*args, **kwargs)
    images, img_masks, lang_tokens, lang_masks = args
    used = [index for index, mask in enumerate(img_masks) if bool(mask.any())]
    if len(used) < len(img_masks):
        images, img_masks = [images[index] for index in used], [img_masks[index] for index in used]
    return call(images, img_masks, lang_tokens, lang_masks)


def unused_views(framework):
    if not _class_method(framework, "embed_prefix") or not hasattr(framework, "image_keys"):
        return False
    from starVLA.fast import _versions

    if not _versions.positional_contract("unused_views", framework.embed_prefix, 4):
        return False
    if _dispatch.state(framework, "embed_prefix", "unused_views") is None:
        _dispatch.install(framework, "embed_prefix", "unused_views", _used)
    return True


# ---------------------------------------------------------------------------------------------- openpi_sdpa


def _sdpa_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """The signature and result of the eager attention functions of the OpenPI Gemma and SigLIP modules."""
    groups = getattr(module, "num_key_value_groups", 1)
    if groups > 1:
        key, value = key.repeat_interleave(groups, dim=1), value.repeat_interleave(groups, dim=1)
    if attention_mask is not None:  # additive, 0 or a large negative number
        attention_mask = attention_mask[:, :, :, : key.shape[-2]].to(query.dtype)
    output = torch.nn.functional.scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, dropout_p=dropout if module.training else 0.0, scale=scaling)
    return output.transpose(1, 2).contiguous(), None


def _dispatcher(original):
    """The module-level eager attention function of an OpenPI modeling module, replaced once for the process: the
    fused attention for the attention modules of a framework that selected openpi_sdpa, the original for every
    other module. The choice is made per attention module, so it holds in every thread, in a gradient-checkpoint
    recomputation, and for any other framework in the process; nothing is swapped while a forward runs."""

    def eager_attention_forward(module, *args, **kwargs):
        if getattr(module, "_starvla_openpi_sdpa", False):
            return _sdpa_attention(module, *args, **kwargs)
        return original(module, *args, **kwargs)

    eager_attention_forward._starvla_original = original
    return eager_attention_forward


def use_sdpa(framework):
    """The attention modules of the framework's OpenPI Gemma and SigLIP models (the PaliGemma language model and
    vision tower, and the action expert) run the fused attention in place of the modeling modules' eager function;
    any other model in the process keeps the eager one."""
    if not callable(getattr(framework, "forward_shared_gemma_layer", None)):
        return False
    try:
        from starVLA.model.modules.vlm.openpi_transformers.gemma import modeling_gemma
        from starVLA.model.modules.vlm.openpi_transformers.siglip import modeling_siglip
    except ImportError:
        return False
    modelings = (modeling_gemma, modeling_siglip)
    if not all(callable(getattr(modeling, "eager_attention_forward", None)) for modeling in modelings):
        return False
    from starVLA.fast import _versions

    try:
        for modeling in modelings:
            _versions.signature(modeling.eager_attention_forward, "module", "query", "key", "value",
                                "attention_mask", "scaling", "dropout")
    except Exception as error:
        return _versions.decline("openpi_sdpa", str(error))
    # the framework's modules of these modeling modules: the attention functions are called with its attention ones
    attention = [m for m in framework.modules() if type(m).__module__ in {modeling.__name__ for modeling in modelings}]
    if not attention:
        return False
    for modeling in modelings:
        if getattr(modeling.eager_attention_forward, "_starvla_original", None) is None:
            modeling.eager_attention_forward = _dispatcher(modeling.eager_attention_forward)
    for module in attention:
        module._starvla_openpi_sdpa = True
    return True


# ---------------------------------------------------------------------------------------------- openpi_compile


def compile_layers(framework):
    """The compiled joint layer returns a zero gradient where eager autograd returns None (the prefix stream's last
    MLP, norm and output projection, which the loss does not reach). DeepSpeed's ZeRO optimizers turn a None gradient
    into zeros themselves, so under DeepSpeed with ZeRO (the starVLA configs: stage 2 or 3) the update is the same; torch's AdamW skips a parameter whose gradient is
    None and applies weight decay to one whose gradient is zero, so there the update would differ.

    So the compiled layers are installed but stay eager until the trainer's engine hook (fast.accelerate_engine, called
    by every starVLA trainer before its first step) has seen a DeepSpeed engine with a ZeRO optimizer stepping this
    framework (that object: not a shallow copy of it). A training loop that steps a torch
    optimizer, or does not call the hook, keeps the eager layers (and is told so once). Not applicable at all with
    STARVLA_DISABLE_DEEPSPEED=1."""
    joint = getattr(framework, "forward_shared_gemma_layer", None)
    language_model = getattr(getattr(framework, "vlm", None), "language_model", None)
    if not callable(joint) or not hasattr(language_model, "layers"):
        return False
    if not _class_method(framework, "forward_shared_gemma_layer"):  # set on the instance: the dispatch would not see it
        return False
    if os.environ.get("STARVLA_DISABLE_DEEPSPEED") == "1":
        _remove(framework, "STARVLA_DISABLE_DEEPSPEED=1")
        return False
    if getattr(framework, "_starvla_openpi_gate", None) is not None:
        return True
    from starVLA.fast import compile as regional

    if not regional._traceable_output_capture():
        return False

    gate = regional.Gate("openpi_compile", "waits for the trainer's DeepSpeed engine (fast.accelerate_engine): with "
                         "another optimizer its zero gradients would be decayed where eager gives None")
    vision_model = getattr(getattr(framework.vlm, "vision_tower", None), "vision_model", None)
    vision_layers = getattr(getattr(vision_model, "encoder", None), "layers", None)
    if vision_layers is not None and len(vision_layers):
        regional._compile_forwards(vision_layers, dynamic=True, options=regional.RANDOM_OPTIONS, gate=gate)
    regional.compile_method(framework, "forward_shared_gemma_layer", variants=len(language_model.layers), gate=gate)
    framework._starvla_openpi_gate = gate
    return True


def _remove(framework, why):
    """Leave (or put back) the framework's layers eager."""
    from starVLA.fast import compile as regional

    removed = regional.uncompile(framework, "forward_shared_gemma_layer")
    vision_model = getattr(getattr(getattr(framework, "vlm", None), "vision_tower", None), "vision_model", None)
    for layer in getattr(getattr(vision_model, "encoder", None), "layers", None) or ():
        removed = regional.uncompile(layer, "forward") or removed
    vars(framework).pop("_starvla_openpi_gate", None)
    print(f"[starVLA.fast] openpi_compile: not applicable without a DeepSpeed ZeRO optimizer ({why}): compiled layers "
          f"give zero gradients where eager gives None, which other optimizers treat differently"
          f"{'; the compiled layers installed before are removed' if removed else ''}", flush=True)


def require_deepspeed(engine):
    """Engine hook, run for every engine whatever STARVLA_FAST selects: openpi_compile's layers start compiling once a
    DeepSpeed engine steps the model, and are removed when another engine does."""
    deepspeed = type(engine).__module__.split(".")[0] == "deepspeed"
    optimizer = getattr(engine, "optimizer", None)
    # a ZeRO optimizer (stage 1/2/3) builds its flat gradients with zeros for None; a DeepSpeed engine without ZeRO
    # steps the client's own optimizer (torch's AdamW, DeepSpeed's FusedAdam), which skips None gradients
    zero = type(optimizer).__module__.startswith("deepspeed.runtime.zero.")
    model = getattr(engine, "module", engine)
    if not isinstance(model, torch.nn.Module):
        return
    for module in model.modules():
        gate = getattr(module, "_starvla_openpi_gate", None)
        if gate is None:
            continue
        if deepspeed and zero:
            from starVLA.fast import compile as regional

            # this framework and its compiled layers (a shallow copy of it is another object: not admitted)
            gate.admit(m for m in module.modules() if getattr(regional.compiled(m, "forward"), "gate", None) is gate)
            gate.admit([module])
        elif deepspeed:
            _remove(module, f"the DeepSpeed engine steps a {type(optimizer).__name__}, not a ZeRO optimizer")
        else:
            _remove(module, f"the trainer steps a {type(engine).__name__}, not a DeepSpeed engine")
