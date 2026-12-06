"""Capability admission for fast paths. TESTED_ON records evidence, not eligibility.

Library contracts are checked here; target-specific contracts and numerical probes
remain at installation/call time. Inspection failures fail closed, once per path.
"""
import ast
import importlib.metadata
import inspect
import textwrap

TESTED_ON = {  # evidence only; never an admission list
    "torch": ("2.6.0", "2.8.0", "2.9.1"),
    "transformers": ("4.57.0", "5.24.1"),
    "deepspeed": ("0.16.9",),
    "diffusers": ("0.36.0",),
}

_ALL = ("torch",)
_TF = ("torch", "transformers")
_DS = ("torch", "deepspeed")
_DIFF = ("torch", "diffusers")
REQUIRES = {  # the libraries whose internals each path relies on
    "sdpa": _TF, "attn_mask": _TF, "hidden_only": _TF, "vision_attn": _TF, "vision_attn_relaxed": _TF,
    "vision_pos": _TF, "worker_prep": _TF, "worker_prep_framework": _TF, "compile_lm": _TF, "compile_vision": _TF,
    "video_prep": _TF + ("diffusers",), "text_longest": _TF + ("diffusers",), "compile_world_model": _TF + ("diffusers",),
    "worker_examples": _TF, "openpi_one_pass": _TF, "unused_views": _TF, "openpi_sdpa": _TF,
    "openpi_compile": _TF + ("deepspeed",),
    "allreduce": _DS, "unit_clip": _DS, "adamw_compiled": _DS, "grad_cast": _DS, "reduce_to_owner": _DS,
    "condition_once": _DIFF, "compile_head": _DIFF + ("transformers",),
    "frozen_no_grad": _ALL, "tf32": _ALL, "gc_freeze": _ALL,
}

_installed = {}
_warned = set()


def installed(library):
    """The installed version of `library`, or None."""
    if library not in _installed:
        try:
            _installed[library] = importlib.metadata.version(library)
        except importlib.metadata.PackageNotFoundError:
            _installed[library] = None
    return _installed[library]


def signature(function, *names, allow_extra_required=False):
    """Require named inputs and reject new mandatory arguments the caller cannot supply."""
    function = getattr(function, "_starvla_original", function)
    parameters = inspect.signature(function).parameters
    missing = set(names) - parameters.keys()
    if missing:
        raise ValueError(f"{getattr(function, '__qualname__', function)} lacks parameters {sorted(missing)}")
    extra = {p.name for p in parameters.values()
             if p.default is inspect.Parameter.empty
             and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
             and p.name not in {*names, "self", "cls"}}
    if extra and not allow_extra_required:
        raise ValueError(f"{getattr(function, '__qualname__', function)} requires new arguments {sorted(extra)}")


def symbol(module, name):
    obj = importlib.import_module(module)
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


def call(module, name, *parameters):
    obj = symbol(module, name)
    if not callable(obj):
        raise ValueError(f"{module}.{name} is not callable")
    if parameters:
        signature(obj, *parameters)
    return obj


def collector_contract():
    try:
        capturing = importlib.import_module("transformers.utils.output_capturing")
    except ModuleNotFoundError as error:
        if error.name != "transformers.utils.output_capturing":
            raise
        # Pre-collector API captures returned layer outputs through local wrappers.
        capture = call("transformers.utils.generic", "check_model_inputs", "func")
        source = inspect.getsource(capture)
        required = ("collected_outputs", "monkey_patched_layers", "original_forward", "make_capture_wrapper")
        if not all(token in source for token in required) or "ContextVar" in source:
            raise ValueError("no recognized layer-return output collection API")
        return
    current = getattr(capturing, "_active_collector", None)
    from starVLA.fast.compile import _ThreadCollector
    if not isinstance(current, _ThreadCollector) and type(current).__name__ != "CompileableContextVar":
        raise ValueError("unknown output collector")
    signature(current.get)
    signature(current.set, "value")
    signature(current.reset, "token")


def _positions():
    call("torch", "is_inference_mode_enabled")
    call("torch", "arange")
    call("torch", "linspace")


def _views():
    call("torch", "cat")
    call("torch", "Tensor.split")


def _unused_views():
    call("torch", "Tensor.any")


def _sdpa():
    call("torch.nn.functional", "scaled_dot_product_attention")
    call("transformers.modeling_utils", "PreTrainedModel.set_attn_implementation", "attn_implementation")


def _vision_hooks():
    # Manual non-reentrant checkpoints have no model flag. Without this API
    # the forward may batch while recomputation uses individual images.
    peek = call("torch._C._autograd", "_top_saved_tensors_default_hooks")
    peek(False)
    hooks = call("torch.autograd.graph", "saved_tensors_hooks", "pack_hook", "unpack_hook")
    with hooks(lambda tensor: tensor, lambda tensor: tensor):
        if peek(False) is None:
            raise ValueError("cannot detect active saved-tensor hooks")


def _vision():
    call("torch.compiler", "is_compiling")
    call("torch.nn.functional", "scaled_dot_product_attention")
    _vision_hooks()


def _mask():
    m = "transformers.masking_utils"
    call(m, "prepare_padding_mask", "attention_mask", "kv_length", "kv_offset", "_slice")
    call(m, "_ignore_causal_mask_sdpa", "padding_mask", "query_length", "kv_length", "kv_offset", "local_attention_size")
    call(m, "causal_mask_function")
    call(m, "AttentionMaskInterface.register", "key", "value")
    signature(symbol(m, "ALL_MASK_ATTENTION_FUNCTIONS")["sdpa"],
              "batch_size", "cache_position", "kv_length", "kv_offset", "mask_function", "attention_mask")


def _hidden():
    call("torch.nn", "Linear.forward", "input")
    for name in ("_global_forward_hooks", "_global_forward_pre_hooks"):
        symbol("torch.nn.modules.module", name)
    # logits_to_keep and plain heads are checked against the actual target in apply/no_logits.


def _compile():
    call("torch", "compile", "dynamic", "fullgraph", "options")
    call("torch.compiler", "is_compiling")
    symbol("torch._dynamo.exc", "TorchDynamoException")
    options = call("torch._inductor", "list_options")()
    if "fallback_random" not in options:
        raise ValueError("Inductor cannot preserve eager random draws (fallback_random missing)")
    collector_contract()


def _openpi_compile():
    _compile()
    for module, name in (("deepspeed.runtime.engine", "DeepSpeedEngine"),
                         ("deepspeed.runtime.zero.stage_1_and_2", "DeepSpeedZeroOptimizer"),
                         ("deepspeed.runtime.zero.stage3", "DeepSpeedZeroOptimizer_Stage3")):
        call(module, name)


def _workers():
    call("torch.nn", "Module.register_forward_pre_hook", "hook", "with_kwargs")
    call("torch.utils.data", "DataLoader.__init__", "dataset", "collate_fn", "num_workers")
    call("transformers", "AutoProcessor.from_pretrained", "pretrained_model_name_or_path")


def _condition():
    call("torch.compiler", "is_compiling")
    call("torch.utils.weak", "WeakIdKeyDictionary")
    m = "diffusers.models.attention_processor"
    call(m, "AttnProcessor2_0.__call__", "attn", "hidden_states", "encoder_hidden_states", "attention_mask", "temb")
    cls = call(m, "Attention", "query_dim", "cross_attention_dim")
    # Tiny CPU instance verifies attributes consumed by the replacement processor.
    import torch
    with torch.random.fork_rng(devices=[]):
        attn = cls(query_dim=8, heads=1, dim_head=8)
    for name in ("spatial_norm", "group_norm", "norm_cross", "residual_connection", "to_q", "to_k", "to_v",
                 "heads", "norm_q", "norm_k", "to_out", "rescale_output_factor"):
        getattr(attn, name)
    signature(attn.prepare_attention_mask, "attention_mask", "target_length", "batch_size")


def _zero(name):
    m = "deepspeed.runtime.zero.stage_1_and_2"
    cls = symbol(m, "DeepSpeedZeroOptimizer")
    if name == "unit_clip":
        signature(cls.unscale_and_clip_grads, "grad_groups_flat", "total_norm")
    elif name == "grad_cast":
        signature(cls.step, "closure")
        # The proxy only implements .to(): every flatten use in step must feed it.
        tree = ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(cls.step))))
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and isinstance(n.func.value, ast.Name) and n.func.value.id == "self" and n.func.attr == "flatten"]
        if not calls or any(not isinstance(parents[n], ast.Attribute) or parents[n].attr != "to" for n in calls):
            raise ValueError("ZeRO step no longer consumes flatten through .to")
    else:
        signature(cls.__init__, "reduce_scatter", "use_multi_rank_bucket_allreduce", allow_extra_required=True)
        signature(cls.average_tensor, "tensor")
        call("deepspeed.comm", "get_world_size", "group")


def _adam():
    call("torch", "compile", "dynamic")
    call("torch.optim.adam", "_fused_adam", "params", "grads", "exp_avgs", "exp_avg_sqs", "max_exp_avg_sqs",
         "state_steps", "grad_scale", "found_inf", "amsgrad", "has_complex", "beta1", "beta2", "lr",
         "weight_decay", "eps", "maximize", "capturable", "differentiable", "decoupled_weight_decay")


def _video():
    _workers()
    call("torch.nn.functional", "interpolate", "input", "size", "mode", "align_corners")


def _text():
    call("transformers.models.umt5.modeling_umt5", "UMT5EncoderModel.forward", "input_ids", "attention_mask")


def _freeze():
    call("torch.nn", "Module.register_forward_pre_hook", "hook")
    call("torch.nn", "Module.requires_grad_", "requires_grad")


def _precision():
    symbol("torch.backends.cuda", "matmul.allow_tf32")
    symbol("torch.backends.cudnn", "allow_tf32")


def _gc():
    call("torch._inductor", "list_options")
    call("gc", "freeze")
    call("gc", "collect")


# Vision/rotary and OpenPI contracts additionally depend on the actual model;
# their installers inspect the selected methods before patching.
CHECKS = {
    "sdpa": _sdpa, "attn_mask": _mask, "hidden_only": _hidden,
    "vision_attn": _vision, "vision_attn_relaxed": _vision, "vision_pos": _positions,
    "worker_prep": _workers, "worker_prep_framework": _workers, "worker_examples": _video,
    "video_prep": _video, "text_longest": _text,
    "compile_lm": _compile, "compile_vision": _compile, "compile_world_model": _compile,
    "compile_head": _compile, "openpi_compile": _openpi_compile,
    "condition_once": _condition, "openpi_one_pass": _views, "unused_views": _unused_views,
    "openpi_sdpa": _sdpa, "frozen_no_grad": _freeze, "tf32": _precision, "gc_freeze": _gc,
    "adamw_compiled": _adam,
    **{name: (lambda name=name: _zero(name)) for name in ("allreduce", "unit_clip", "grad_cast", "reduce_to_owner")},
}


def decline(name, reason):
    if name not in _warned:
        _warned.add(name)
        print(f"[starVLA.fast] {name}: capability check failed ({reason}); upstream code runs (path declined)", flush=True)
    return False


def allowed(name):
    try:
        for library in REQUIRES[name]:
            if installed(library) is None:
                raise ValueError(f"{library} is not installed")
        CHECKS[name]()
    except Exception as error:
        return decline(name, f"{type(error).__name__}: {error}")
    return True


def vision_contract(modeling, attention_name, model_name):
    """Validate the selected family's attention and rotary call before replacing it."""
    _vision_hooks()
    signature(getattr(modeling, attention_name).forward, "hidden_states", "cu_seqlens", "position_embeddings")
    signature(getattr(modeling, model_name).forward, "hidden_states", "grid_thw")
    signature(modeling.apply_rotary_pos_emb_vision, "q", "k", "cos", "sin")
    signature(modeling.ALL_ATTENTION_FUNCTIONS["sdpa"], "module", "query", "key", "value", "attention_mask", "scaling", "dropout")


def position_contract(visual, modeling):
    """Check before any table method is replaced (no partially installed patch)."""
    try:
        helpers = importlib.import_module("transformers.vision_utils")
    except ModuleNotFoundError as error:
        if error.name != "transformers.vision_utils":
            raise
        helpers = None
    shared = [value for name, value in vars(modeling).items()
              if name.startswith("get_") and callable(value)
              and (getattr(helpers, name, None) is value or hasattr(value, "_starvla_original"))]
    if shared:
        for helper in shared:
            original = getattr(helper, "_starvla_original", helper)
            signature(original, "kwargs", allow_extra_required=True)
            parameters = list(inspect.signature(original).parameters.values())
            if not parameters or parameters[0].kind not in (inspect.Parameter.POSITIONAL_ONLY,
                                                           inspect.Parameter.POSITIONAL_OR_KEYWORD):
                raise ValueError("vision helper no longer takes a grid as its first argument")
        return
    signature(visual.rot_pos_emb, "grid_thw")
    getattr(visual, "spatial_merge_size")
    if "qwen2_5_vl" in modeling.__name__:
        signature(visual.get_window_index, "grid_thw")
        getattr(visual, "window_size")
        getattr(visual, "patch_size")
    if "qwen3_vl" in modeling.__name__:
        signature(visual.fast_pos_embed_interpolate, "grid_thw")
        getattr(visual, "num_grid_per_side")
        getattr(visual.pos_embed, "weight")
        getattr(visual.config, "spatial_merge_size")


def positional_contract(name, function, count):
    """Check the positional call a wrapper makes, including methods with *args."""
    try:
        inspect.signature(function).bind(*([None] * count))
    except (TypeError, ValueError) as error:
        return decline(name, str(error))
    return True
