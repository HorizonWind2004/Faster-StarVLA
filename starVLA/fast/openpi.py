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
import inspect
import os
import types

import torch
from starVLA.fast import _owned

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


class _EmbedPrefix(_owned.Owned):
    """The framework's `embed_prefix`, replaced on the instance by a module-level object that holds the framework (not
    a closure over it, its bound method or its VLM): a deep copy of the framework gets one that calls the copy's
    method and the copy's VLM, and the framework stays picklable."""

    def __init__(self, owner):
        self.owner = owner
        self.replaced = vars(owner).get("embed_prefix")  # set on the instance before (the other path), if any

    def original(self, *args, **kwargs):
        if self.replaced is not None:
            return self.replaced(*args, **kwargs)
        return type(self.owner).embed_prefix(self.owner, *args, **kwargs)

    @property
    def __signature__(self):
        return inspect.signature(
            self.replaced if self.replaced is not None else type(self.owner).embed_prefix.__get__(self.owner)
        )


def _installed(framework, marker):
    """Is a path with this marker among the embed_prefix replacements of this framework?"""
    function = vars(framework).get("embed_prefix")
    while function is not None:
        if getattr(function, marker, False):
            return True
        function = getattr(function, "replaced", None)
    return False


class _EmbeddedViews:
    """The framework's VLM, with embed_image answering from the views embedded together (by object identity of
    the view tensors of this call); everything else is the VLM's own."""

    def __init__(self, vlm, embedded):
        self._vlm, self._embedded = vlm, embedded

    def embed_image(self, image):
        return self._embedded[id(image)]

    def __getattr__(self, name):
        return getattr(self._vlm, name)


class _WithVLM:
    """The framework as embed_prefix sees it during one call: its own attributes, with `vlm` replaced for this call
    only. Nothing on the framework or its VLM is changed, so concurrent calls do not see each other's views."""

    def __init__(self, owner, vlm):
        self._owner, self.vlm = owner, vlm

    def __getattr__(self, name):
        return getattr(self._owner, name)


class _ViewsTogether(_EmbedPrefix):
    _starvla_one_pass = True

    def __call__(self, images, img_masks, lang_tokens, lang_masks):
        images = list(images)
        if len(images) < 2 or any(image.shape != images[0].shape for image in images):
            return self.original(images, img_masks, lang_tokens, lang_masks)
        vlm = self.owner.vlm
        together = vlm.embed_image(torch.cat(images)).split(images[0].shape[0])
        stand_in = _WithVLM(self.owner, _EmbeddedViews(vlm, {id(image): part for image, part in zip(images, together)}))
        if self.replaced is None:
            embed_prefix = types.MethodType(type(self.owner).embed_prefix, stand_in)
        else:  # a replacement set before: the same one, bound to the stand-in (a method of the framework, or ours)
            embed_prefix = _owned.rebind(self.replaced, self.owner, stand_in)
            if embed_prefix is self.replaced:  # something else: it cannot be given the stand-in; view by view
                return self.original(images, img_masks, lang_tokens, lang_masks)
        return embed_prefix(images, img_masks, lang_tokens, lang_masks)


def one_pass(framework):
    embed_prefix = getattr(framework, "embed_prefix", None)
    vlm = getattr(framework, "vlm", None)
    if not callable(embed_prefix) or not callable(getattr(vlm, "embed_image", None)):
        return False
    if not _installed(framework, "_starvla_one_pass"):
        _owned.install(framework, "embed_prefix", _ViewsTogether(framework))
    return True


# ---------------------------------------------------------------------------------------------- unused_views


class _UsedViews(_EmbedPrefix):
    _starvla_unused_views = True

    def __call__(self, images, img_masks, lang_tokens, lang_masks):
        used = [index for index, mask in enumerate(img_masks) if bool(mask.any())]
        if len(used) < len(img_masks):
            images, img_masks = [images[index] for index in used], [img_masks[index] for index in used]
        return self.original(images, img_masks, lang_tokens, lang_masks)


def unused_views(framework):
    embed_prefix = getattr(framework, "embed_prefix", None)
    if not callable(embed_prefix) or not hasattr(framework, "image_keys"):
        return False
    if not _installed(framework, "_starvla_unused_views"):
        _owned.install(framework, "embed_prefix", _UsedViews(framework))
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
    """Not without DeepSpeed (STARVLA_DISABLE_DEEPSPEED=1: the trainer steps a torch AdamW). The compiled joint layer
    returns a zero gradient where eager autograd returns None (the prefix stream's last MLP, norm and output
    projection, which the loss does not reach). DeepSpeed's ZeRO optimizers turn a None gradient into zeros
    themselves, so under DeepSpeed the update is the same; torch's AdamW skips a parameter whose gradient is None and
    applies weight decay to one whose gradient is zero, so there the update would differ."""
    joint = getattr(framework, "forward_shared_gemma_layer", None)
    language_model = getattr(getattr(framework, "vlm", None), "language_model", None)
    if not callable(joint) or not hasattr(language_model, "layers"):
        return False
    if os.environ.get("STARVLA_DISABLE_DEEPSPEED") == "1":
        _remove(framework, "STARVLA_DISABLE_DEEPSPEED=1")
        return False
    if getattr(framework, "_starvla_openpi_compiled", False):
        return True
    from starVLA.fast import compile as regional

    vision_model = getattr(getattr(framework.vlm, "vision_tower", None), "vision_model", None)
    vision_layers = getattr(getattr(vision_model, "encoder", None), "layers", None)
    if vision_layers is not None and len(vision_layers):
        regional._compile_forwards(vision_layers, dynamic=True, options=regional.RANDOM_OPTIONS)
    regional.compile_method(framework, "forward_shared_gemma_layer", variants=len(language_model.layers))
    framework._starvla_openpi_compiled = True
    return True


def _remove(framework, why):
    """Leave (or put back) the framework's layers eager: the compiled joint layer gives zero gradients where eager
    gives None, which torch's AdamW treats differently from DeepSpeed's optimizers."""
    from starVLA.fast import compile as regional

    removed = regional.uncompile(framework, "forward_shared_gemma_layer")
    vision_model = getattr(getattr(getattr(framework, "vlm", None), "vision_tower", None), "vision_model", None)
    for layer in getattr(getattr(vision_model, "encoder", None), "layers", None) or ():
        removed = regional.uncompile(layer, "forward") or removed
    vars(framework).pop("_starvla_openpi_compiled", None)
    print(f"[starVLA.fast] openpi_compile: not applicable without DeepSpeed ({why}): compiled layers give zero "
          f"gradients where eager gives None, which torch's AdamW treats differently"
          f"{'; the compiled layers installed before are removed' if removed else ''}", flush=True)


def require_deepspeed(engine):
    """Engine hook, run for every engine whatever STARVLA_FAST selects: a model that the trainer does not step with
    DeepSpeed (a torch optimizer, e.g. STARVLA_DISABLE_DEEPSPEED=1 set after the model was built) loses
    openpi_compile here, before its first step."""
    if type(engine).__module__.split(".")[0] == "deepspeed":
        return
    model = getattr(engine, "module", engine)
    if isinstance(model, torch.nn.Module):
        for module in model.modules():
            if getattr(module, "_starvla_openpi_compiled", False):
                _remove(module, f"the trainer steps a {type(engine).__name__}, not a DeepSpeed engine")
