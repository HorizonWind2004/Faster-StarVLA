"""starVLA.fast on tiny random-weight backbones (CPU, seconds): the selection syntax, and that every exact backbone
fast path leaves hidden states, logits and gradients bitwise identical on Qwen3-VL and Qwen2.5-VL. With
STARVLA_TEST_VLMS set to model directories, also worker_prep with their real processors.

    python tests/test_fast_paths.py        # or: pytest tests/test_fast_paths.py
"""
import inspect
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

import torch

BACKBONE_PATHS = ("attn_mask", "hidden_only", "vision_attn", "vision_pos")


def _tiny(family):
    torch.manual_seed(0)
    text = dict(vocab_size=160, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, max_position_embeddings=512, pad_token_id=0, bos_token_id=1, eos_token_id=2,
                rope_scaling={"rope_type": "default", "mrope_section": [4, 2, 2]})  # head_dim 16 = 2 * (4 + 2 + 2)
    if family == "qwen3_5":  # transformers 5: three linear-attention layers and one full-attention layer
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

        text = dict(vocab_size=160, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=16, linear_key_head_dim=16, linear_value_head_dim=16,
                    linear_num_key_heads=2, linear_num_value_heads=4, max_position_embeddings=512, pad_token_id=0,
                    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [1, 1, 0],
                                     "mrope_interleaved": True, "partial_rotary_factor": 0.25})
        vision = dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=4, patch_size=4, spatial_merge_size=2,
                      temporal_patch_size=2, out_hidden_size=64, num_position_embeddings=36)
        config = Qwen3_5Config(text_config=text, vision_config=vision, image_token_id=150, video_token_id=151,
                               vision_start_token_id=152, vision_end_token_id=153)
        return Qwen3_5ForConditionalGeneration._from_config(config, attn_implementation="sdpa").float()
    if family == "qwen3":
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        vision = dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=4, patch_size=4, spatial_merge_size=2,
                      temporal_patch_size=2, out_hidden_size=64, num_position_embeddings=36,
                      deepstack_visual_indexes=[0])
        config = Qwen3VLConfig(text_config=text, vision_config=vision, image_token_id=150, video_token_id=151,
                               vision_start_token_id=152, vision_end_token_id=153)
        model = Qwen3VLForConditionalGeneration._from_config(config, attn_implementation="sdpa")
    else:
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

        vision = dict(depth=3, hidden_size=32, intermediate_size=64, num_heads=4, patch_size=4, spatial_merge_size=2,
                      temporal_patch_size=2, out_hidden_size=64, window_size=16, fullatt_block_indexes=[1],
                      spatial_patch_size=4)
        config = Qwen2_5_VLConfig(text_config=text, vision_config=vision, image_token_id=150, video_token_id=151,
                                  vision_start_token_id=152, vision_end_token_id=153)
        model = Qwen2_5_VLForConditionalGeneration._from_config(config, attn_implementation="sdpa")
    return model.float()


def _inputs(model, grids):
    """Two samples; `grids` lists the (h, w) patch grid of each image, split evenly between the samples."""
    torch.manual_seed(1)
    vision = model.config.vision_config
    patch_dim = 3 * vision.temporal_patch_size * vision.patch_size**2
    merge = vision.spatial_merge_size**2
    per_sample = len(grids) // 2
    rows = []
    for sample in range(2):
        ids = [5, 6]
        for h, w in grids[sample * per_sample:(sample + 1) * per_sample]:
            ids += [152] + [150] * (h * w // merge) + [153]
        ids += list(range(10, 14 + 3 * sample))  # different text lengths: left padding on the shorter sample
        rows.append(ids)
    length = max(len(r) for r in rows)
    input_ids = torch.tensor([[0] * (length - len(r)) + r for r in rows])
    attention_mask = torch.tensor([[0] * (length - len(r)) + [1] * len(r) for r in rows])
    inputs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=torch.randn(sum(h * w for h, w in grids), patch_dim),
        image_grid_thw=torch.tensor([[1, h, w] for h, w in grids]),
    )
    if "mm_token_type_ids" in inspect.signature(type(model).forward).parameters:
        inputs["mm_token_type_ids"] = (input_ids == 150).long()  # transformers 5: the modality of every token
    return inputs


def _vision_attention_calls(model, inputs):
    """Number of scaled_dot_product_attention calls inside one forward of the vision tower."""
    import torch.nn.functional as F

    with torch.no_grad():  # let vision_attn probe this shape before the calls are counted
        model.model.visual(inputs["pixel_values"], grid_thw=inputs["image_grid_thw"])
    calls, original = [0], F.scaled_dot_product_attention

    def counting(*args, **kwargs):
        calls[0] += 1
        return original(*args, **kwargs)

    F.scaled_dot_product_attention = counting
    try:
        with torch.no_grad():
            model.model.visual(inputs["pixel_values"], grid_thw=inputs["image_grid_thw"])
    finally:
        F.scaled_dot_product_attention = original
    return calls[0]


def _run(model, inputs, **extra):
    model.zero_grad()
    outputs = model(**inputs, output_attentions=False, output_hidden_states=True, return_dict=True, **extra)
    hidden = outputs.hidden_states[-1]
    hidden.float().pow(2).mean().backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return hidden.detach().clone(), grads, outputs


def _partition(model):
    """Simulate partitioned parameters with owner and external-consumer gather scopes.

    Qwen3.5 reads conv1d.weight directly in its parent: gather it there too. This
    is a test double, not real ZeRO-3. Returns the function that undoes it.
    """
    data = {p: p.data for p in model.parameters()}
    active = dict.fromkeys(data, 0)
    for p in data:
        p.data = torch.empty(0, dtype=p.dtype)

    def owned(module):
        params = list(module.parameters(recurse=False))
        if type(module).__name__ == "Qwen3_5GatedDeltaNet":
            params += list(module.conv1d.parameters())
        return params

    def gather(module, args):
        for p in owned(module):
            active[p] += 1
            p.data = data[p]

    def release(module, args, output):
        for p in owned(module):
            active[p] -= 1
            if not active[p]:
                p.data = torch.empty(0, dtype=p.dtype)

    handles = []
    for module in model.modules():
        if next(iter(owned(module)), None) is not None:
            handles += [module.register_forward_pre_hook(gather), module.register_forward_hook(release)]

    def undo():
        for handle in handles:
            handle.remove()
        for p, tensor in data.items():
            p.data = tensor

    return undo


def _partitioned_forward(model, inputs, **extra):
    """Hidden states and logits of a forward on partitioned parameters."""
    undo = _partition(model)
    try:
        outputs = model(**inputs, output_attentions=False, output_hidden_states=True, return_dict=True, **extra)
        return outputs.hidden_states[-1].detach().clone(), outputs.logits.detach().clone()
    finally:
        undo()


def _generate(model, inputs):
    """Greedy tokens of generate(), and the head inputs it made (one row of positions per step when the model's
    forward is seen to accept logits_to_keep)."""
    shapes = []
    handle = model.lm_head.register_forward_pre_hook(lambda module, args: shapes.append(tuple(args[0].shape)))
    model.eval()
    try:
        with torch.inference_mode():
            tokens = model.generate(**inputs, max_new_tokens=4, do_sample=False)
    finally:
        handle.remove()
        model.train()
    return tokens, shapes


def _picklable(model):
    import io

    try:
        torch.save(model, io.BytesIO())
        return True
    except Exception:
        return False


def _check_copies(family, model, inputs, reference, picklable, extra=None):
    """A deep copy (an EMA or teacher copy) runs on its own weights, and the model can be pickled."""
    import copy
    import io

    twin = copy.deepcopy(model)
    with torch.no_grad():
        for parameter in twin.parameters():
            parameter.zero_()
    kwargs = dict(output_attentions=False, output_hidden_states=True, return_dict=True, **(extra or {}))
    with torch.no_grad():
        ours, theirs = model(**inputs, **kwargs), twin(**inputs, **kwargs)
    assert torch.equal(ours.hidden_states[-1], reference), f"{family}: the model changed when it was copied"
    assert not torch.equal(theirs.hidden_states[-1], reference), f"{family}: a deep copy runs the original's weights"
    assert torch.equal(theirs.logits, torch.zeros_like(theirs.logits)), f"{family}: a deep copy uses the original's head"
    assert type(ours) is type(theirs), (type(ours), type(theirs))
    if not picklable:  # transformers 5 keeps a local function on the model: it cannot be pickled, patched or not
        return
    buffer = io.BytesIO()
    torch.save(model, buffer)
    buffer.seek(0)
    loaded = torch.load(buffer, weights_only=False)
    with torch.no_grad():
        again = loaded(**inputs, **kwargs)
    assert type(again) is type(ours) and torch.equal(again.hidden_states[-1], reference)
    assert torch.equal(again.logits, ours.logits), f"{family}: the pickled model's logits differ"


def _check_mask_builder():
    """The registered mask builder against the one it replaces, also where the two are called with a padding mask for
    another batch size (the original raises, or takes the first rows)."""
    from transformers import masking_utils

    ours = masking_utils.ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]
    theirs = getattr(ours, "_starvla_original", None)
    if theirs is None:  # not registered here (another transformers version)
        return

    def outcome(builder, **arguments):
        try:
            return builder(**arguments)
        except Exception as error:
            return type(error)

    generator = torch.Generator().manual_seed(0)
    for batch, rows, queries, offset in (
        (3, 3, 5, 0),
        (3, 1, 5, 0),
        (2, 4, 6, 0),
        (1, 3, 4, 2),
        (4, 4, 1, 7),
        (2, 2, 3, 3),
    ):
        kv_length = queries + offset
        mask = (torch.rand(rows, kv_length, generator=generator) > 0.3).long()
        for skip in (True, False):
            arguments = dict(
                batch_size=batch,
                cache_position=torch.arange(offset, offset + queries),
                kv_length=kv_length,
                attention_mask=mask,
                allow_is_causal_skip=skip,
            )
            a, b = outcome(ours, **arguments), outcome(theirs, **arguments)
            same = (
                (a is b)
                if not torch.is_tensor(a) or not torch.is_tensor(b)
                else (a.shape == b.shape and torch.equal(a, b))
            )
            assert same, f"mask builder differs for batch {batch}, {rows} mask rows: {a} / {b}"


def _generate_with_hidden_states(model, inputs):
    """generate() asked for hidden states: every step is a hidden-only call, whose logits generate() then reads."""
    model.eval()
    try:
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=3, do_sample=False, output_hidden_states=True,
                                 return_dict_in_generate=True)
    finally:
        model.train()
    return out.sequences, out.hidden_states[-1][-1]


def _check(family):
    from starVLA import fast

    model = _tiny(family).train()
    inference_first, no_windows = "first seen under inference_mode", "window layout unavailable"
    cases = {"uniform": [(8, 8)] * 4, "mixed sizes": [(8, 8), (8, 12), (4, 8), (8, 8)], inference_first: [(4, 12)] * 4,
             no_windows: [(12, 8)] * 4}
    reference = {}
    calls_before = _vision_attention_calls(model, _inputs(model, cases["uniform"]))
    for name, grids in cases.items():
        hidden, grads, outputs = _run(model, _inputs(model, grids))
        reference[name] = (hidden, grads, outputs.logits.detach().clone())
    signature = inspect.signature(model.forward)
    picklable = _picklable(model)  # before anything is patched
    generated = _generate(model, _inputs(model, cases["uniform"]))
    generated_hidden = _generate_with_hidden_states(model, _inputs(model, cases["uniform"]))
    # the emulation of partitioned parameters, where the upstream code itself runs on it (Qwen3.5 reads a child
    # module's weight in its parent's forward)
    try:
        hidden, logits = _partitioned_forward(model, _inputs(model, cases["uniform"]))
        partitioned = True
    except Exception:
        partitioned = False
    assert not partitioned or (
        torch.equal(hidden, reference["uniform"][0]) and torch.equal(logits, reference["uniform"][2]))

    os.environ["STARVLA_FAST"] = ",".join(BACKBONE_PATHS)
    from starVLA.fast import hidden_only

    interface = SimpleNamespace(model=model)
    applied, skipped = fast._run("backbone", interface)
    # transformers 5 builds its masks differently: attn_mask checks its builder against the installed one first
    expected = [p for p in BACKBONE_PATHS if p in fast.selection() and not (p == "attn_mask" and p in skipped)]
    assert sorted(applied) == sorted(expected) and set(skipped) <= {"attn_mask"}, (applied, skipped)
    # what a framework that reads hidden states only passes (hidden_only): the model's own logits_to_keep=1
    extra = hidden_only.no_logits(interface)
    assert extra == {"logits_to_keep": 1}, extra

    # DeepSpeed ZeRO-3: parameters exist only inside their module's forward, the lazily computed logits included.
    # First, so that the patched forward meets these grids with nothing cached.
    for name in ("uniform", "mixed sizes") if partitioned else ():
        hidden, _ = _partitioned_forward(model, _inputs(model, cases[name]), **extra)
        assert torch.equal(hidden, reference[name][0]), f"{family} / {name}: hidden state differs when partitioned"
        hidden, logits = _partitioned_forward(model, _inputs(model, cases[name]))
        assert torch.equal(logits, reference[name][2]), f"{family} / {name}: logits differ when partitioned"
    from starVLA.model.modules.vlm import monkey_patch

    def unavailable(*args):  # transformers >= 5.17: the Qwen2.5-VL vision model has no get_window_index
        raise AttributeError("no get_window_index")

    for name, grids in cases.items():
        if name == inference_first:  # predict_action() meets a grid before training does: nothing it caches may
            with torch.inference_mode():  # be an inference tensor, which autograd refuses to save for backward
                model(**_inputs(model, grids), output_hidden_states=True, return_dict=True)
        window_layout = monkey_patch._window_layout
        if name == no_windows:  # the layout cannot be derived for this grid: the forward runs as upstream
            monkey_patch._window_layout = unavailable
        try:
            hidden, grads, outputs = _run(model, _inputs(model, grids), **extra)
        finally:
            monkey_patch._window_layout = window_layout
        ref_hidden, ref_grads, ref_logits = reference[name]
        assert torch.equal(hidden, ref_hidden), f"{family} / {name}: hidden state differs"
        assert grads.keys() == ref_grads.keys()
        for key in grads:
            assert torch.equal(grads[key], ref_grads[key]), f"{family} / {name}: gradient of {key} differs"
        assert outputs.logits.shape[1] == 1  # the last position only (its value: another matrix-product shape)
        _, _, plain = _run(model, _inputs(model, grids))  # a call without `extra` is the model's own, full logits
        assert torch.equal(plain.logits, ref_logits), f"{family} / {name}: logits differ"
    _check_mask_builder()
    # what was memoized is kept on the model it was made for (not under its address, which another model may get)
    if "vision_attn" in applied:
        assert set(model.model.visual.__dict__["_starvla_tables"]) >= {"layouts"}, model.model.visual.__dict__.keys()
    # generate() reads the signature of forward (position_ids, logits_to_keep, attention_mask): same tokens, and
    # the same head inputs
    assert inspect.signature(model.forward) == signature, f"{family}: the signature of forward changed"
    assert inspect.signature(model.lm_head.forward) == inspect.signature(type(model.lm_head).forward.__get__(model.lm_head))
    tokens, head_inputs = _generate(model, _inputs(model, cases["uniform"]))
    assert torch.equal(tokens, generated[0]), f"{family}: generate() returns other tokens"
    assert head_inputs == generated[1], f"{family}: generate() calls the head on {head_inputs}, was {generated[1]}"
    tokens, last_hidden = _generate_with_hidden_states(model, _inputs(model, cases["uniform"]))
    assert torch.equal(tokens, generated_hidden[0]) and torch.equal(last_hidden, generated_hidden[1]), \
        f"{family}: generate(output_hidden_states=True) differs"
    _check_copies(family, model, _inputs(model, cases["uniform"]), reference["uniform"][0], picklable, extra)
    # a call with labels takes the upstream path
    inputs = _inputs(model, cases["uniform"])
    assert model(**inputs, labels=inputs["input_ids"], output_hidden_states=True).loss is not None
    # the batched vision attention really ran on the uniform case: one attention call per vision layer
    calls_after = _vision_attention_calls(model, inputs)
    depth = len(model.model.visual.blocks)
    # (transformers >= 5.17 has no get_window_index: there the window-attention layers of Qwen2.5-VL stay as upstream)
    every_layer = family != "qwen2_5" or hasattr(type(model.model.visual), "get_window_index")
    if "vision_attn" in applied:
        assert depth <= calls_after < calls_before and (calls_after == depth or not every_layer), (calls_before, calls_after)
    else:
        assert calls_after == calls_before
    from starVLA.fast import vision_attn

    if "vision_attn" in applied:
        assert vision_attn.decisions and all(vision_attn.decisions.values()), vision_attn.decisions  # probes ran, passed
    print(f"ok {family}: {len(grads)} gradients, hidden states and logits bitwise identical "
          f"({', '.join(cases)}; generate(), deep copy{', pickle' if picklable else ''}; "
          f"fast paths: {', '.join(applied)}); vision attention calls per forward {calls_before} -> {calls_after}")


def _check_flash_attention():
    """A backbone loaded with flash-attention. At the exact level it keeps flash-attention and the SDPA-only fast
    paths report "not applicable" instead of failing in the first training step; at the all level it is switched to
    SDPA first, and then they apply."""
    from starVLA import fast
    from starVLA.fast.attention import _implementations

    model = _tiny("qwen2_5")
    for config in (model.config, model.model.visual.config, model.model.language_model.config):
        config._attn_implementation_internal = "flash_attention_2"  # cannot be loaded this way without a GPU
    os.environ["STARVLA_FAST"] = "exact"
    applied, skipped = fast._run("backbone", SimpleNamespace(model=model))
    assert applied == ["hidden_only", "vision_pos"], applied
    assert skipped == [p for p in ("attn_mask", "vision_attn", "worker_prep", "video_prep") if p in fast.selection()], skipped  # worker_prep: no processor on this bare model
    assert _implementations(model) == {"flash_attention_2"}
    os.environ["STARVLA_FAST"] = "all"
    applied, skipped = fast._run("backbone", SimpleNamespace(model=model))
    # transformers 5 builds its masks differently: attn_mask checks its builder against the installed one first
    declined = [p for p in ("attn_mask",) if p in skipped]
    assert applied == [p for p in ("sdpa", "attn_mask", "hidden_only", "vision_attn", "vision_pos", "vision_attn_relaxed",
                                   "compile_lm", "compile_vision") if p in fast.selection() and p not in declined], applied
    assert skipped == declined + ["worker_prep", "video_prep", "compile_world_model", "text_longest"] and \
        _implementations(model) == {"sdpa"}, skipped
    with torch.no_grad():  # an inference call: the compiled layers are for training calls
        model.eval()(**_inputs(model, [(4, 4), (4, 4)]), output_hidden_states=True, return_dict=True)
    print(f"ok flash-attention: kept at the exact level, SDPA at the all level ({', '.join(applied)})")


class _Samples:
    """Six samples the way the LeRobot datasets return them: two views, an instruction, a state, an action chunk."""

    def __init__(self, count=6):
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        import numpy as np
        from PIL import Image

        rng = np.random.default_rng(index)
        return {
            "image": [Image.fromarray(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)) for _ in range(2)],
            "lang": "put the bowl on the plate" + " and then close the drawer" * (index % 3),
            "state": rng.uniform(-1, 1, (1, 8)).astype(np.float32),
            "action": rng.normal(size=(8, 7)),
        }


def _same_batch(batch):
    return batch


class _Shell(torch.nn.Module):
    """Stands for the Hugging Face model: its device, its inner model, and a forward that shows what it was given."""

    device = property(lambda self: torch.device("cpu"))

    def __init__(self, core):
        super().__init__()
        self.model, self.seen = core, None

    def forward(self, **kwargs):
        self.seen = kwargs


def _check_worker_prep(model_dir):
    """worker_prep with the real processor of `model_dir` (no weights are loaded): what the interface returns for a
    batch whose inputs a data-loader worker built is what it returns without workers, for a framework that passes the
    instruction unchanged and for two that edit it; any other call is answered by the interface itself."""
    import torch.nn as nn
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader
    from transformers import AutoConfig, AutoProcessor

    from starVLA import fast
    from starVLA.dataloader import worker_prep
    from starVLA.fast import worker_prep as registered
    from starVLA.model.framework.share_tools import add_discretized_state_to_instruction

    assert registered.stats is worker_prep.input_stats
    os.environ["STARVLA_FAST"] = "worker_prep"

    if "Qwen2.5-VL" in model_dir:
        from transformers import Qwen2_5_VLModel as core_class

        from starVLA.model.modules.vlm.QWen2_5 import _QWen_VL_Interface as interface_class
    else:
        from transformers import Qwen3VLModel as core_class

        from starVLA.model.modules.vlm.QWen3 import _QWen3_VL_Interface as interface_class
    cfg = OmegaConf.create(
        {
            "framework": {"name": "QwenGR00T", "qwenvl": {"base_vlm": model_dir}, "action_model": {"action_horizon": 8}},
            "datasets": {"vla_data": {}},
        }
    )
    core = core_class.__new__(core_class)  # get_rope_index reads only the config
    nn.Module.__init__(core)
    core.config = AutoConfig.from_pretrained(model_dir)

    def new_interface():
        interface = interface_class.__new__(interface_class)
        nn.Module.__init__(interface)
        interface.processor = AutoProcessor.from_pretrained(model_dir)
        interface.processor.tokenizer.padding_side = "left"
        interface.config, interface.model = cfg, _Shell(core)
        return interface

    interface = new_interface()
    shell = interface.model
    original = interface.build_qwenvl_inputs

    applied, skipped = fast._run("backbone", interface)
    assert applied == ["worker_prep"] and not skipped, (applied, skipped)

    suffix = f" Please predict the next 8 robot actions: <action>{'🔍' * 8}<action>."
    with_state = lambda batch: add_discretized_state_to_instruction(
        [e["lang"] for e in batch], [e["state"] for e in batch]
    )
    prompts = {
        "QwenGR00T": lambda batch: [e["lang"] for e in batch],
        "QwenPI_v3": with_state,
        "QwenOFT": lambda batch: [instruction + suffix for instruction in with_state(batch)],
    }
    for framework, prompt in prompts.items():
        cfg.framework.name = framework
        loader = DataLoader(
            _Samples(),
            batch_size=2,
            num_workers=2,
            collate_fn=fast.worker_collate(cfg, _same_batch),
            multiprocessing_context="spawn" if framework == "QwenOFT" else None,
        )  # must pickle
        used = worker_prep.input_stats["used"]
        for batch in loader:
            images, instructions = [e["image"] for e in batch], prompt(batch)
            got = interface.build_qwenvl_inputs(images=images, instructions=instructions)
            reference = original(images=images, instructions=instructions)
            position_ids, _ = core.get_rope_index(
                input_ids=reference["input_ids"],
                image_grid_thw=reference["image_grid_thw"],
                attention_mask=reference["attention_mask"],
            )
            # the keys are the interface's own; the workers' position ids reach a forward on exactly these tensors
            assert type(got) is type(reference) and set(got.keys()) == set(reference.keys())
            for key in reference.keys():
                assert torch.equal(got[key], reference[key]) and got[key].dtype == reference[key].dtype, (framework, key)
            shell(**got, output_hidden_states=True)
            assert torch.equal(shell.seen["position_ids"], position_ids), framework
            for changed in (
                {"input_ids": got["input_ids"].clone()},  # other tensors (generate(), a framework that edits them)
                {"attention_mask": got["attention_mask"].clone()},
                {"position_ids": position_ids + 1},  # the caller's own
                {"inputs_embeds": torch.zeros(1)},
            ):
                shell(**{**got, **changed})
                assert shell.seen.get("position_ids") is changed.get("position_ids"), (framework, list(changed))
            got["attention_mask"][0, 0] = got["attention_mask"][0, 0].clone()  # modified in place since
            shell(**got)
            assert "position_ids" not in shell.seen, framework
        assert worker_prep.input_stats["used"] == used + 3, (framework, worker_prep.input_stats)
    # one batch per case from here on (what the workers built is handed over once)
    cfg.framework.name = "QwenOFT"
    loader = DataLoader(
        _Samples(40), batch_size=2, num_workers=1, collate_fn=fast.worker_collate(cfg, _same_batch)
    )
    batches = iter(loader)
    stats = worker_prep.input_stats

    def case():
        batch = next(batches)
        return batch, [e["image"] for e in batch], prompts["QwenOFT"](batch)

    def identical(got, images, instructions):
        reference = original(images=images, instructions=instructions)
        return set(got.keys()) == set(reference.keys()) and all(
            torch.equal(got[k], reference[k]) for k in reference.keys()
        )

    # a prompt the workers did not expect: the interface answers itself
    batch, images, instructions = case()
    other = interface.build_qwenvl_inputs(images=images, instructions=["something else"] * 2)
    shell(**other)
    assert "position_ids" not in shell.seen and stats["other prompt"] == 1 and stats["used"] == 9
    # the same call twice: the second is answered by the interface, with the same tensors
    first = interface.build_qwenvl_inputs(images=images, instructions=instructions)
    again = interface.build_qwenvl_inputs(images=images, instructions=instructions)
    assert stats["used"] == 10 and all(torch.equal(first[k], again[k]) for k in first.keys())
    # copies of the images with the same pixels (a framework that resizes to the size they have)
    batch, images, instructions = case()
    copies = interface.build_qwenvl_inputs(
        images=[[im.copy() for im in sample] for sample in images], instructions=instructions
    )
    assert stats["used"] == 11 and identical(copies, images, instructions)
    # an image edited in place after the workers saw it: built from what it is now
    batch, images, instructions = case()
    images[0][0].paste(0, (0, 0, 64, 64))
    edited = interface.build_qwenvl_inputs(images=images, instructions=instructions)
    assert stats["used"] == 11 and identical(edited, images, instructions), "an image edited in place went unnoticed"
    # the processor or the config changed after the DataLoader was made: built from what they are now
    for change, undo in (
        (lambda: interface.processor.tokenizer.add_tokens(["<|test_token|>"]), None),
        (lambda: setattr(interface.processor.image_processor, "max_pixels", 96 * 96), None),
        (
            lambda: OmegaConf.update(
                cfg, "datasets.vla_data.CoT_prompt", "Task: {instruction} Think first.", force_add=True
            ),
            None,
        ),
    ):
        batch, images, instructions = case()
        changed_before = stats["changed since"]
        change()
        late = interface.build_qwenvl_inputs(images=images, instructions=instructions)
        assert stats["used"] == 11 and stats["changed since"] == changed_before + 1, stats
        assert identical(late, images, instructions)
    # a DataLoader made now carries the interface as it is now
    loader = DataLoader(
        _Samples(40), batch_size=2, num_workers=1, collate_fn=fast.worker_collate(cfg, _same_batch)
    )
    batches = iter(loader)
    batch, images, instructions = case()
    now = interface.build_qwenvl_inputs(images=images, instructions=instructions)
    assert stats["used"] == 12 and identical(now, images, instructions)
    # under inference mode (predict_action) the worker's inputs are used; tensors made under it (a copy to the GPU)
    # carry no position ids, the model derives them
    batch, images, instructions = case()
    with torch.inference_mode():
        inferred = interface.build_qwenvl_inputs(images=images, instructions=instructions)
        assert stats["used"] == 13 and identical(inferred, images, instructions)
        shell(**{key: value.clone() for key, value in inferred.items()})
    assert "position_ids" not in shell.seen
    # a deep copy (an EMA or teacher copy) and a pickle have their own builder; the worker's inputs fit a copy too
    import copy
    import pickle

    twin = copy.deepcopy(interface)
    from starVLA.fast import _dispatch

    state = lambda owner: _dispatch.state(owner, "build_qwenvl_inputs", "worker_prep")
    assert state(twin) is not None and state(twin) is not state(interface)
    batch, images, instructions = case()
    taken = twin.build_qwenvl_inputs(images=images, instructions=instructions)
    assert stats["used"] == 14 and identical(taken, images, instructions)
    shell.seen = None
    assert state(pickle.loads(pickle.dumps(interface))).key == state(interface).key
    # a second interface in the process (a teacher, another checkpoint): each takes only what was built for it
    second = new_interface()
    assert fast._run("backbone", second)[0] == ["worker_prep"]
    loader = DataLoader(_Samples(), batch_size=2, num_workers=1, collate_fn=fast.worker_collate(cfg, _same_batch))
    batch = next(iter(loader))
    images, instructions = [e["image"] for e in batch], prompts["QwenOFT"](batch)
    mine = interface.build_qwenvl_inputs(images=images, instructions=instructions)
    assert stats["used"] == 14, "an interface took inputs that were built for another one"
    theirs = second.build_qwenvl_inputs(images=images, instructions=instructions)
    assert stats["used"] == 15 and set(mine.keys()) == set(theirs.keys())
    # a framework whose training call the workers cannot make (QwenFast passes `solutions`): nothing is built
    cfg.framework.name = "QwenFast"
    assert fast.worker_collate(cfg, _same_batch) is _same_batch
    # a DataLoader for another recipe than the model that was set up: nothing is built
    cfg.framework.name = "QwenGR00T"
    other_recipe = OmegaConf.create({"framework": {"name": "QwenGR00T", "qwenvl": {"base_vlm": "another/model"}}})
    assert fast.worker_collate(other_recipe, _same_batch) is _same_batch
    # too little shared memory for the workers' tensors: the batches are left as they are
    assert isinstance(fast.worker_collate(cfg, _same_batch), worker_prep.Collate)
    worker_prep._MIN_SHARED_MEMORY = 1 << 62
    assert fast.worker_collate(cfg, _same_batch) is _same_batch
    print(
        f"ok worker_prep {os.path.basename(model_dir)}: inputs built in workers are identical for "
        f"{', '.join(prompts)} ({', '.join(sorted(reference.keys()))}; position ids through the forward hook)"
    )


class _PixelProcessor:
    """A processor without files: token ids from the prompt's characters, pixels from the images (left padding)."""

    def __call__(self, prompts, images):
        from transformers import BatchFeature

        width = max(len(p) for p in prompts)
        ids = torch.tensor([[0] * (width - len(p)) + [ord(c) % 256 for c in p] for p in prompts])
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts])
        pixels = torch.stack(
            [torch.stack([torch.as_tensor(np.asarray(im), dtype=torch.float32) for im in views]) for views in images]
        )
        return BatchFeature(data={"input_ids": ids, "attention_mask": mask, "pixel_values": pixels})


class _OwnBuilderFramework(torch.nn.Module):
    """A framework that builds its backbone's inputs itself, as MiniCPM-RobotManip does."""

    def __init__(self):
        super().__init__()
        self.processor = _PixelProcessor()
        self.config = None
        self.template = "The robot is a test arm. {instruction}"
        self.model = torch.nn.Linear(2, 2)  # stands for the backbone + head
        self.model.device = torch.device("cpu")

    @staticmethod
    def _strip(text):
        return text.strip()

    def _format_instruction(self, instruction):
        return self.template.format(instruction=self._strip(instruction))

    def _build_vlm_inputs(self, images, instructions):
        return self.processor([self._format_instruction(i) for i in instructions], images).to(self.model.device)


def test_worker_prep_framework():
    """worker_prep_framework: a framework's own _build_vlm_inputs runs in the data-loader workers on a stand-in (its
    processor, plain settings and methods); the framework gets identical inputs, and any other call is built by the
    framework itself."""
    from torch.utils.data import DataLoader

    from starVLA import fast
    from starVLA.dataloader import worker_prep

    framework = _OwnBuilderFramework()
    original = framework._build_vlm_inputs
    os.environ["STARVLA_FAST"] = "worker_prep_framework"
    applied, _ = fast._run("framework", framework)
    assert applied == ["worker_prep_framework"], applied
    cfg = SimpleNamespace(framework={"name": "MiniCPMRobotManip"})
    collate = fast.worker_collate(cfg, _same_batch)
    assert fast.worker_collate(cfg, collate) is collate  # wrapped once
    loader = DataLoader(_Samples(), batch_size=2, num_workers=2, collate_fn=collate, multiprocessing_context="spawn")
    used = worker_prep.input_stats["used"]
    for batch in loader:
        images, instructions = [e["image"] for e in batch], [e["lang"] for e in batch]
        got, reference = framework._build_vlm_inputs(images, instructions), original(images, instructions)
        assert got.keys() == reference.keys() and all(torch.equal(got[k], reference[k]) for k in reference.keys())
    assert worker_prep.input_stats["used"] == used + 3, worker_prep.input_stats
    other = framework._build_vlm_inputs(images, ["something else"] * 2)  # built by the framework itself
    assert torch.equal(other["input_ids"], original(images, ["something else"] * 2)["input_ids"])
    print("ok worker_prep_framework: a framework's own input construction in the workers, identical inputs")


class _VideoBackbone(torch.nn.Module):
    """The image encoding loop of starVLA's Wan interface, without the VAE."""

    size = (480, 832)

    def __init__(self):
        super().__init__()
        from diffusers.video_processor import VideoProcessor

        self.video_processor = VideoProcessor(vae_scale_factor=16)

    def _encode_images_vae(self, images, num_frames=None):
        height, width = 480, 832
        preprocessed = []
        for sample_imgs in images:
            video_tensor = self.video_processor.preprocess_video(sample_imgs, height=height, width=width)
            preprocessed.append(video_tensor)
        return preprocessed

    encode = _encode_images_vae


class _CosmosBackbone(torch.nn.Module):
    """The same loop as starVLA's Cosmos-Predict2 interface has it: another method name, another size."""

    size = (320, 576)

    def __init__(self):
        super().__init__()
        from diffusers.video_processor import VideoProcessor

        self.video_processor = VideoProcessor(vae_scale_factor=8)

    def _encode_images(self, images, num_frames=None):
        height, width = 320, 576
        preprocessed = []
        for sample_imgs in images:
            video_tensor = self.video_processor.preprocess_video(sample_imgs, height=height, width=width)
            preprocessed.append(video_tensor)
        return preprocessed

    encode = _encode_images


def test_video_prep():
    """video_prep: a world model's per-sample image preprocessing in the data-loader workers; the interface's loop
    gets identical tensors for the batch's own images and computes any other call itself."""
    try:
        from diffusers.video_processor import VideoProcessor
    except ImportError:
        print("skipped video_prep: no diffusers")
        return
    import copy
    import pickle

    from torch.utils.data import DataLoader

    from starVLA import fast
    from starVLA.dataloader import worker_prep
    from starVLA.fast import world_model

    stats = world_model.video_stats
    assert stats is worker_prep.video_stats
    os.environ["STARVLA_FAST"] = "video_prep"
    for backbone_class in (_VideoBackbone, _CosmosBackbone):
        backbone = backbone_class()
        height, width = backbone.size
        reference = VideoProcessor(vae_scale_factor=backbone.video_processor.config.vae_scale_factor)
        applied, _ = fast._run("backbone", backbone)
        assert applied == ["video_prep"], (backbone_class.__name__, applied)

        def same(tensors, images):
            return all(
                torch.equal(got, reference.preprocess_video(sample, height=height, width=width))
                for got, sample in zip(tensors, images, strict=True)
            )

        collate = fast.worker_collate(SimpleNamespace(framework={"name": "WanGR00T"}), _same_batch)
        loader = DataLoader(
            _Samples(12), batch_size=2, num_workers=2, collate_fn=collate, multiprocessing_context="spawn"
        )
        batches = iter(loader)
        used = stats["used"]
        for _ in range(3):
            batch = next(batches)  # alive while it is used, as in a training step
            images = [e["image"] for e in batch]
            assert same(backbone.encode(images), images)
        assert stats["used"] == used + 6, stats
        # the same call again (handed over once), and copies of the images: computed here, the same tensors
        copies = [[im.copy() for im in sample] for sample in images]
        assert same(backbone.encode(images), images) and same(backbone.encode(copies), images)
        assert stats["used"] == used + 6, stats
        # an image edited in place after the workers saw it: computed from what it is now
        batch = next(batches)
        images = [e["image"] for e in batch]
        images[0][0].paste(0, (0, 0, 64, 64))
        assert same(backbone.encode(images), images) and stats["used"] == used + 7, stats  # the second sample only
        # the processor's settings changed after the DataLoader was made: computed here
        batch = next(batches)
        images = [e["image"] for e in batch]
        setting = backbone.video_processor.config.resample
        backbone.video_processor._processor._internal_dict = type(backbone.video_processor.config)(
            {**backbone.video_processor.config, "resample": "bilinear" if setting != "bilinear" else "lanczos"}
        )
        changed = backbone.encode(images)
        assert stats["used"] == used + 7, stats
        backbone.video_processor._processor._internal_dict = type(backbone.video_processor.config)(
            {**backbone.video_processor.config, "resample": setting}
        )
        assert not same(changed, images) or setting == "bilinear"  # it did use the changed setting
        # a deep copy and a pickle of the backbone work, and a copy takes what was built for the original
        twin = copy.deepcopy(backbone)
        assert pickle.loads(pickle.dumps(backbone.video_processor)).config == backbone.video_processor.config
        batch = next(batches)
        images = [e["image"] for e in batch]
        assert same(twin.encode(images), images) and stats["used"] == used + 9, stats
        del loader, batches
    print("ok video_prep: a world model's image preprocessing in the workers (Wan, Cosmos-Predict2), identical tensors")


def _check_condition_once():
    """The action DiT with conditioning that is 4 copies of 3 rows, made with repeat_condition (what the flow-matching
    frameworks hand it): with condition_once the key / value projections see 3 rows instead of 12, and loss and
    gradients are the same up to rounding (fp64 here). Conditioning that is not repeated runs as before."""
    from starVLA.fast import condition_once
    from starVLA.fast.condition_once import repeat_condition
    from starVLA.model.modules.action_model.flow_matching_head.cross_attention_dit import DiT

    class Framework(torch.nn.Module):  # a framework whose forward marks its repeated conditioning
        marks_repeated_condition = True

        def __init__(self, dit):
            super().__init__()
            self.dit = dit

        def forward(self, *args, **kwargs):
            return self.dit(*args, **kwargs)

    projected, projections = [], set()
    linear = torch.nn.Linear.forward

    def counted(module, x):  # the rows each cross-attention key projection computes
        if module in projections:
            projected.append(x.shape[0])
        return linear(module, x)

    def step(layerwise, repeats, fast):
        torch.manual_seed(0)
        dit = DiT(num_attention_heads=4, attention_head_dim=16, output_dim=32, num_layers=4, dropout=0.0,
                  interleave_self_attention=True, cross_attention_dim=48).train().double()
        if fast:
            assert condition_once.apply(Framework(dit))
        condition = [repeat_condition(torch.randn(3, 11, 48, dtype=torch.double), repeats) for _ in range(4)]
        mask = torch.ones(3 * repeats, 11, dtype=torch.bool)
        mask[:, -2:] = False
        projected.clear()
        projections.clear()
        projections.update(block.attn1.to_k for block in dit.transformer_blocks if block.attn1.is_cross_attention)
        loss = dit(hidden_states=torch.randn(3 * repeats, 5, 64, dtype=torch.double),
                   encoder_hidden_states=condition if layerwise else condition[0],
                   timestep=torch.randint(0, 1000, (3 * repeats,)), encoder_attention_mask=mask,
                   return_pre_output=True).pow(2).mean()
        loss.backward()
        return loss.item(), torch.cat([p.grad.flatten() for p in dit.parameters() if p.grad is not None]), list(projected)

    torch.nn.Linear.forward = counted
    try:
        cases = [(layerwise, repeats) for layerwise in (False, True) for repeats in (4, 1)]
        before = [step(*case, fast=False) for case in cases]
        assert not condition_once.apply(torch.nn.Linear(2, 2))
        for (layerwise, repeats), (loss, grads, projected_before) in zip(cases, before):
            fast_loss, fast_grads, fast_projected = step(layerwise, repeats, fast=True)
            assert abs(fast_loss - loss) <= 1e-12 * abs(loss) and (fast_grads - grads).norm() <= 1e-10 * grads.norm()
            assert projected_before == [3 * repeats] * 2 and fast_projected == [3] * 2, (projected_before, fast_projected)
    finally:
        torch.nn.Linear.forward = linear
    print("ok condition_once: key / value projections on 3 rows instead of 12, loss and gradients equal to rounding")


def test_cast_while_flattening():
    """The fp32 gradient that DeepSpeed's step builds is bit for bit the same when it is cast while it is flattened."""
    import torch

    from starVLA.fast import deepspeed

    class DeepSpeedZeroOptimizer:  # the two lines of DeepSpeedZeroOptimizer.step that the path touches
        cpu_offload = False
        flatten = staticmethod(torch._C._nn.flatten_dense_tensors)

        def step(self, closure=None):
            self.result = self.flatten(self.gradients).to(torch.float32)

    class Engine:
        optimizer = DeepSpeedZeroOptimizer()

    torch.manual_seed(0)
    base = torch.randn(4, 5, 6).to(torch.bfloat16)
    Engine.optimizer.gradients = [base, base.transpose(0, 2), torch.randn(7).to(torch.bfloat16), torch.zeros(3, dtype=torch.bfloat16)]
    Engine.optimizer.step()
    expected = Engine.optimizer.result
    assert deepspeed.cast_while_flattening(Engine) and deepspeed.cast_while_flattening(Engine)
    Engine.optimizer.step()
    assert Engine.optimizer.result.dtype == torch.float32 and torch.equal(Engine.optimizer.result, expected)
    assert Engine.optimizer.flatten is DeepSpeedZeroOptimizer.flatten  # restored after the step
    assert not deepspeed.cast_while_flattening(object())
    print("ok cast_while_flattening: the fp32 gradient is identical")

    class DeepSpeedZeroOptimizer:  # noqa: F811  DeepSpeed's clipping, verbatim
        loss_scale, clip_grad = 1.0, 1.0

        def unscale_and_clip_grads(self, grad_groups_flat, total_norm):
            combined_scale = self.loss_scale
            if self.clip_grad > 0.:
                clip = ((total_norm / self.loss_scale) + 1e-6) / self.clip_grad
                clip = torch.clamp(clip, min=1.0)
                combined_scale = clip * self.loss_scale
            for grad in grad_groups_flat:
                grad.data.mul_(1. / combined_scale)

    class Engine:  # noqa: F811
        optimizer = DeepSpeedZeroOptimizer()

    gradient = torch.randn(1000)
    gradient[:4] = torch.tensor([0.0, -0.0, float("inf"), 1e-42])
    for norm in (0.25, 0.999998, 1.0, 3.0):
        expected, actual = gradient.clone(), gradient.clone()
        DeepSpeedZeroOptimizer.unscale_and_clip_grads(Engine.optimizer, [expected], torch.tensor(norm))
        assert deepspeed.skip_unit_clip(Engine)
        Engine.optimizer.unscale_and_clip_grads([actual], torch.tensor(norm))
        assert torch.equal(actual, expected) and torch.equal(torch.signbit(actual), torch.signbit(expected)), norm
        assert torch.equal(actual, gradient) == (norm < 0.9999985), norm  # untouched exactly when nothing is clipped
    print("ok skip_unit_clip: the gradient is identical with and without clipping")


def test_plain_allreduce():
    """The in-place all-reduce is taken only where it is bitwise identical to DeepSpeed's default reduction: one or
    two ranks, gradients communicated in bf16 or fp32. The arithmetic of the two paths is compared here as well."""
    try:
        from deepspeed import comm
    except Exception as error:
        print(f"skipped plain_allreduce: no deepspeed ({type(error).__name__})")
        return
    from starVLA.fast import deepspeed

    world_size = comm.get_world_size

    def decision(ranks, communication, dtype=torch.bfloat16):
        class DeepSpeedZeroOptimizer:
            reduce_scatter, dp_process_group = True, None

        optimizer = DeepSpeedZeroOptimizer()
        optimizer.communication_data_type, optimizer.dtype = communication, dtype
        comm.get_world_size = lambda group=None: ranks
        try:
            applied = deepspeed.plain_allreduce(SimpleNamespace(optimizer=optimizer))
        finally:
            comm.get_world_size = world_size
        assert applied == (optimizer.reduce_scatter is False)
        return applied

    assert decision(1, torch.bfloat16) and decision(2, torch.bfloat16) and decision(2, torch.float32)
    assert not decision(3, torch.bfloat16) and not decision(8, torch.float32)
    assert not decision(2, torch.float16) and not decision(2, torch.float32, dtype=torch.float16)
    assert not deepspeed.plain_allreduce(object())
    # default path: each rank halves, then the sum; in place: the sum, then half (DeepSpeed 0.16.9)
    generator = torch.Generator().manual_seed(0)
    for dtype in (torch.bfloat16, torch.float32):
        a, b = (torch.randn(1 << 16, generator=generator).to(dtype) for _ in range(2))
        assert torch.equal(a / 2 + b / 2, (a + b) * 0.5), dtype  # ordinary gradient values: the same bits
    tiny = torch.tensor([1e-45], dtype=torch.float32)  # the documented exception: a half that is not representable
    assert (tiny / 2 + tiny / 2).item() == 0.0 and ((tiny + tiny) * 0.5).item() > 0.0
    half = torch.tensor([40000.0], dtype=torch.float16)
    assert torch.isinf((half + half) * 0.5).all() and torch.isfinite(half / 2 + half / 2).all()  # why fp16 is declined
    print("ok plain_allreduce: taken on one or two ranks with bf16 / fp32 gradients, declined for fp16 or more ranks")


def test_compile_fallbacks():
    """compile_world_model finds the blocks of a world-model backbone; a layer the compiler cannot handle runs eagerly
    instead of failing the step; hidden_only does not apply to a model without logits_to_keep."""
    import torch

    from starVLA.fast import compile as regional
    from starVLA.fast import hidden_only

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 4)

        def forward(self, x):
            return self.linear(x)

    class World(torch.nn.Module):
        def __init__(self, name):
            super().__init__()
            self.transformer = torch.nn.Module()
            setattr(self.transformer, name, torch.nn.ModuleList([Block(), Block()]))

    for name in ("blocks", "transformer_blocks"):
        assert regional.apply_world_model(World(name)), name
    assert not regional.apply_world_model(torch.nn.Linear(2, 2))

    def broken(x):  # the first compiled call fails in the compiler: from then on the eager forward runs
        raise torch._dynamo.exc.Unsupported("cannot compile this")

    original_compile = torch.compile
    torch.compile = lambda function, **kwargs: broken
    try:
        call = regional._compiled_for_training(lambda x: x + 1, dynamic=True)
    finally:
        torch.compile = original_compile
    x = torch.zeros(2, requires_grad=True)
    assert torch.equal(call(x), x + 1) and torch.equal(call(x), x + 1)

    class Wrapper(torch.nn.Module):  # no logits_to_keep: hidden_only does not apply, nothing is changed
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Linear(4, 3)

        def forward(self, x, output_hidden_states=False, labels=None, return_dict=True):
            logits = self.lm_head(x)
            return {"logits": logits.softmax(-1), "hidden_states": (x,)}

    vlm = torch.nn.Module()
    vlm.model = Wrapper()
    assert not hidden_only.apply(vlm) and hidden_only.no_logits(vlm) == {} and "forward" not in vars(vlm.model)
    class Head(torch.nn.Module):  # dropout in a compiled head block draws the same masks as eager
        def __init__(self):
            super().__init__()
            self.linear, self.dropout = torch.nn.Linear(16, 16), torch.nn.Dropout(0.2)

        def forward(self, x):
            return self.dropout(self.linear(x)) + x

    torch.manual_seed(0)
    head = Head().train()
    compiled = regional._compiled_for_training(head.forward, dynamic=True, options=regional.HEAD_OPTIONS)
    for rows in (4, 7):
        results = []
        for function in (head.forward, compiled):
            x = torch.randn(rows, 16, generator=torch.Generator().manual_seed(rows), requires_grad=True)
            head.zero_grad()
            torch.manual_seed(1)
            function(x).sum().backward()
            results.append((x.grad.clone(), head.linear.weight.grad.clone(), torch.randn(2)))
        assert all(torch.equal(a, b) for a, b in zip(*results)), rows
    print("ok compile and hidden_only fallbacks; compile_world_model finds Wan / Cosmos-Predict2 blocks; "
          "a compiled head's dropout draws eager's masks")


def test_other_backbones():
    """Pieces for Qwen3.5, Gemma 4, MiniCPM-V and Florence-2 that need no weights: the compile paths of Florence-2 and
    of remote-code MiniCPM-V; a layer structure that fails to compile is not tried again, another one still is;
    hidden_only leaves interfaces that keep few logits (Gemma 4 soft-caps them) alone; the memoized
    transformers.vision_utils helpers return the upstream values and honour precomputed tables."""
    import torch

    from starVLA.fast import compile as regional
    from starVLA.fast import hidden_only, vision_pos

    def tree(path):
        root = torch.nn.Module()
        node = root
        names = path.split(".")
        for name in names[:-1]:
            child = torch.nn.Module()
            setattr(node, name, child)
            node = child
        setattr(node, names[-1], torch.nn.ModuleList([torch.nn.Linear(2, 2)]))
        return root

    assert regional.apply_lm(tree("model.language_model.model.encoder.layers"))  # Florence-2
    assert regional.apply_lm(tree("model.llm.model.layers"))  # MiniCPM-V, remote code
    assert regional.apply_vision(tree("model.vision_tower.blocks"))  # Florence-2's DaViT
    assert regional.apply_vision(tree("model.vpm.encoder.layers"))
    assert regional.apply_vision(tree("model.model.vision_tower.encoder.layers"))  # Gemma 4, MiniCPM-V 4.6

    class Linear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = torch.nn.Linear(2, 2)

        def forward(self, x):
            return self.inner(x)

    class Full(Linear):
        def __init__(self):
            super().__init__()
            self.inner = torch.nn.Identity()

    attempts = []

    def fake_compile(function, **kwargs):
        def compiled(*args, **kw):
            attempts.append(type(function.__self__.inner).__name__)
            if isinstance(function.__self__.inner, torch.nn.Linear):
                raise torch._dynamo.exc.Unsupported("cannot trace this kernel")
            return function(*args, **kw)
        return compiled

    original_compile = torch.compile
    torch.compile = fake_compile
    try:
        layers = [Linear(), Full(), Linear(), Full()]
        failed = set()  # the layers of one model, compiled together
        calls = [regional._compiled_for_training(layer.forward, dynamic=True, failed=failed) for layer in layers]
    finally:
        torch.compile = original_compile
    x = torch.ones(1, 2, requires_grad=True)
    for layer, call in zip(layers, calls):
        assert torch.equal(call(x), layer.forward(x))
    assert attempts == ["Linear", "Identity", "Identity"], attempts  # the second linear-attention layer is not tried

    class SoftCapped(torch.nn.Module):  # Gemma 4: logits_to_keep=1 and soft-capped logits
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Linear(4, 3)

        def forward(self, x, output_hidden_states=False, labels=None, return_dict=True, logits_to_keep=0):
            logits = self.lm_head(x[:, -logits_to_keep:] if logits_to_keep else x)
            return {"logits": torch.tanh(logits / 30.0) * 30.0, "hidden_states": (x,)}

    vlm = torch.nn.Module()
    vlm.model = SoftCapped()
    assert hidden_only.apply(vlm)
    x = torch.randn(2, 5, 4)
    out = vlm.model(x, output_hidden_states=True, logits_to_keep=1)
    assert isinstance(out, dict) and torch.equal(out["logits"], SoftCapped.forward(vlm.model, x, logits_to_keep=1)["logits"])

    counted = []

    def get_vision_position_ids(grid_thw, spatial_merge_size, include_temporal=False, kwargs=None):
        if kwargs is not None and (position_ids := kwargs.pop("position_ids", None)) is not None:
            return position_ids
        counted.append(1)
        return torch.arange(int(grid_thw.prod(-1).sum())) * spatial_merge_size

    memo = vision_pos._memoized_helper(get_vision_position_ids)
    grid = torch.tensor([[1, 4, 4], [1, 4, 4]])
    first = memo(grid, 2, kwargs={})
    again = memo(grid.clone(), 2, kwargs={})
    assert torch.equal(first, get_vision_position_ids(grid, 2)) and again is first and len(counted) == 2
    assert not torch.equal(memo(grid, 1), first)  # another argument: computed
    given = {"position_ids": torch.zeros(3)}
    assert torch.equal(memo(grid, 2, kwargs=given), torch.zeros(3)) and not given  # popped, as upstream does
    assert torch.equal(memo(torch.tensor([[1, 2, 2]]), 2), get_vision_position_ids(torch.tensor([[1, 2, 2]]), 2))
    with torch.inference_mode():  # an inference-mode grid has no version counter; its tables are inference tensors
        inferred = memo(torch.tensor([[1, 4, 4], [1, 4, 4]]), 2)
        assert torch.equal(inferred, first) and inferred is not first and inferred.is_inference()
    trained = memo(grid, 2)  # a training step after it gets the table made outside inference mode
    assert trained is first and not trained.is_inference()
    from starVLA import fast

    framework = torch.nn.Module()  # MiniCPM-RobotManip: the framework's own model holds the backbone as `vlm`
    framework.model = torch.nn.Module()
    framework.model.vlm = _tiny("qwen3")
    os.environ["STARVLA_FAST"] = "vision_pos"
    fast.accelerate_framework(framework)
    assert vars(framework.model.vlm.model.visual).get("_starvla_vision_pos")  # the backbone paths reached it
    interface = SimpleNamespace(model=_tiny("qwen3"))  # a backbone that went through get_vlm_model is not redone
    fast.accelerate_backbone(interface)
    framework.model.vlm = interface.model
    calls = []
    original_run = fast._run
    fast._run = lambda hook, target: calls.append(hook) or ([], [])
    try:
        fast.accelerate_framework(framework)
    finally:
        fast._run = original_run
    assert calls == ["framework"], calls
    os.environ.pop("STARVLA_FAST")
    print("ok other backbones: Florence-2 / MiniCPM-V compile paths, one failed compile per layer structure, "
          "hidden_only with logits_to_keep, memoized vision_utils helpers, a framework's own backbone")


def test_gemma4_sdpa():
    """Gemma 4 loads only with eager attention (its audio tower has no SDPA): the sdpa path moves the language model
    and the vision tower to SDPA, keeps the audio tower on eager and leaves the logits equal up to rounding; an eager
    model that could run SDPA as a whole is left alone. Needs transformers 5."""
    try:
        from transformers import Gemma4AudioConfig, Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig
        from transformers import Gemma4VisionConfig
    except ImportError:
        print("skipped gemma4_sdpa: this transformers has no Gemma 4")
        return
    import torch

    from starVLA.fast import attention, attention_implementation

    text = Gemma4TextConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                            num_key_value_heads=1, head_dim=16, global_head_dim=16, vocab_size=300,
                            hidden_size_per_layer_input=16, vocab_size_per_layer_input=300, num_kv_shared_layers=0,
                            sliding_window=8, layer_types=["sliding_attention", "full_attention"])
    vision = Gemma4VisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                num_key_value_heads=4, head_dim=8)
    audio = Gemma4AudioConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=4)
    config = Gemma4Config(text_config=text.to_dict(), vision_config=vision.to_dict(), audio_config=audio.to_dict())
    torch.manual_seed(0)
    model = Gemma4ForConditionalGeneration._from_config(config, attn_implementation="eager").float().eval()
    ids = torch.randint(5, 250, (2, 12))
    mask = torch.ones_like(ids)
    mask[0, :3] = 0
    with torch.no_grad():
        eager = model(input_ids=ids, attention_mask=mask).logits
    assert attention.use_sdpa(SimpleNamespace(model=model))
    assert attention_implementation(model.model.language_model) == "sdpa"
    assert attention_implementation(model.model.vision_tower) == "sdpa"
    assert attention_implementation(model.model.audio_tower) == "eager"
    with torch.no_grad():
        sdpa = model(input_ids=ids, attention_mask=mask).logits
    assert (sdpa[1] - eager[1]).abs().max() < 1e-5 and (sdpa[0, 3:] - eager[0, 3:]).abs().max() < 1e-5
    from starVLA.fast import compile as regional

    shared = Gemma4TextConfig(**dict(text.to_dict(), num_hidden_layers=3, num_kv_shared_layers=1,
                                     layer_types=["sliding_attention", "full_attention", "full_attention"]))
    torch.manual_seed(0)
    lm = Gemma4ForConditionalGeneration._from_config(
        Gemma4Config(text_config=shared.to_dict(), vision_config=vision.to_dict(), audio_config=audio.to_dict()),
        attn_implementation="eager").float().train().model.language_model
    with_cache = lm(input_ids=ids, attention_mask=mask, use_cache=True)
    regional._no_training_cache(lm)  # compile_lm: training forwards without a cache, keys and values still shared
    without = lm(input_ids=ids, attention_mask=mask, use_cache=True)
    assert with_cache.past_key_values is not None and without.past_key_values is None
    assert torch.equal(with_cache.last_hidden_state, without.last_hidden_state)
    # a batch without padding: SDPA gets no mask (is_causal); with compile_lm, transformers builds the causal mask
    sdpa_lm = model.train().model.language_model
    seen = []
    for layer in sdpa_lm.layers:
        def spy(*args, _forward=layer.forward, **kwargs):
            seen.append(kwargs.get("attention_mask"))
            return _forward(*args, **kwargs)
        layer.forward = spy
    upstream_full = model(input_ids=ids, use_cache=False).logits
    assert any(m is None for m in seen)
    # the multimodal model builds the masks before it calls its language model: the setting covers its whole forward
    for _ in range(2):  # once only
        regional._causal_mask_for_none(sdpa_lm.layers, sdpa_lm, "model.model.language_model.layers", SimpleNamespace(model=model))
    seen.clear()
    filled_full = model(input_ids=ids, use_cache=False).logits
    assert all(isinstance(m, torch.Tensor) for m in seen) and (filled_full - upstream_full).abs().max() < 1e-5
    with torch.no_grad():  # not for inference calls
        seen.clear()
        model(input_ids=ids, use_cache=False)
        assert any(m is None for m in seen)
    on_purpose = _tiny("qwen3")
    on_purpose.set_attn_implementation("eager")
    assert not attention.use_sdpa(SimpleNamespace(model=on_purpose))
    assert attention_implementation(on_purpose) == "eager"
    print("ok gemma4 sdpa: language model and vision tower on SDPA, audio tower eager, logits equal up to rounding; "
          "training forwards without a cache give the same hidden states with shared keys and values")


def test_minicpm_v_sdpa():
    """MiniCPM-V 4.6 loaded with flash-attention: off flash-attention its vision attention runs one call per image
    slice and per 2 x 2 window after reading the chunk lengths to the host in every layer, so the sdpa path switches
    the language model only and the vision tower keeps flash-attention (and compile_vision does not apply to it).
    Needs transformers 5."""
    try:
        from transformers import MiniCPMV4_6Config, MiniCPMV4_6ForConditionalGeneration
    except ImportError:
        print("skipped minicpm_v_sdpa: this transformers has no MiniCPM-V 4.6")
        return
    from starVLA.fast import attention, attention_implementation
    from starVLA.fast import compile as regional

    config = MiniCPMV4_6Config()
    vision, text = config.vision_config, config.text_config
    vision.hidden_size, vision.intermediate_size, vision.num_hidden_layers, vision.num_attention_heads = 32, 64, 2, 2
    text.hidden_size, text.intermediate_size, text.num_hidden_layers, text.vocab_size = 64, 128, 4, 300
    text.num_attention_heads, text.num_key_value_heads, text.head_dim = 4, 2, 16
    text.linear_key_head_dim = text.linear_value_head_dim = 16
    text.linear_num_key_heads = text.linear_num_value_heads = 2
    text.layer_types = ["linear_attention"] * 3 + ["full_attention"]
    model = MiniCPMV4_6ForConditionalGeneration._from_config(config, attn_implementation="sdpa")
    for module in model.modules():
        if hasattr(getattr(module, "config", None), "_attn_implementation"):
            module.config._attn_implementation_internal = "flash_attention_2"  # cannot be loaded this way without a GPU
    vlm = SimpleNamespace(model=model)
    assert attention.use_sdpa(vlm)
    assert attention_implementation(model.model.language_model) == "sdpa"
    kinds = {(type(m).__name__, m.config._attn_implementation) for m in model.modules()
             if type(m).__name__.endswith("Attention") and hasattr(m, "config")}
    assert ("MiniCPMV4_6VisionAttention", "flash_attention_2") in kinds, kinds
    assert ("MiniCPMV4_6VisionAttention", "sdpa") not in kinds, kinds
    assert not regional.apply_vision(vlm)

    # MiniCPM-RobotManip loads MiniCPM-V 4.6 with SDPA: the language model stays there, the per-chunk vision tower
    # moves to flash-attention (accepted without a GPU here); without flash-attention it keeps SDPA
    for flash in (True, False):
        model = MiniCPMV4_6ForConditionalGeneration._from_config(config, attn_implementation="sdpa")
        tower = model.model.vision_tower
        if flash:
            tower._check_and_adjust_attn_implementation = lambda implementation, **_: implementation
        else:
            def refuse(implementation, **_):
                raise ImportError("flash_attn is not installed")
            tower._check_and_adjust_attn_implementation = refuse
        vlm = SimpleNamespace(model=model)
        assert attention.use_sdpa(vlm) is flash
        assert attention_implementation(model.model.language_model) == "sdpa"
        vision = {m.config._attn_implementation for m in model.modules() if type(m).__name__ == "MiniCPMV4_6VisionAttention"}
        assert vision == {"flash_attention_2" if flash else "sdpa"}, vision
        assert not regional.apply_vision(vlm)
    print("ok minicpm_v sdpa: language model on SDPA, the per-chunk vision tower on flash-attention (kept, or moved "
          "there from SDPA); compile_vision leaves per-chunk towers alone")


class _NoGradBackbone(torch.nn.Module):
    """A world-model interface the way Wan's is written: text encoder and VAE called under no_grad only."""

    def __init__(self):
        super().__init__()
        self.text_encoder, self.vae, self.transformer = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)

    def forward(self, x):
        device = next(self.text_encoder.parameters()).device
        with torch.no_grad():
            text = self.text_encoder(x.to(device))
            latents = self.vae(x)
        return self.transformer(text + latents)


class _GradVaeBackbone(_NoGradBackbone):
    def decode(self, x):
        return self.vae(x)  # outside no_grad: the VAE may receive a gradient


class _SpatialFramework(torch.nn.Module):
    """A framework the way ABot-M0 is written: its own spatial model called under no_grad only."""

    def __init__(self):
        super().__init__()
        self.spatial_model, self.head = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)

    def forward(self, x):
        with torch.no_grad():
            tokens = self.spatial_model(x)
        return self.head(tokens)


class _AliasFramework(torch.nn.Module):
    """The same model, also reached through an alias outside no_grad: it gets gradients and must stay trainable."""

    def __init__(self):
        super().__init__()
        self.spatial_model, self.head = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)

    def forward(self, x):
        with torch.no_grad():
            self.spatial_model(x)
        encoder = self.spatial_model
        return self.head(encoder(x))


def test_frozen_no_grad():
    """frozen_no_grad leaves a world model's no_grad-only sub-models out of the optimizer when the weight decay rounds
    away; and the upstream AdamW update (zero gradient) leaves such parameters bitwise unchanged."""
    from omegaconf import OmegaConf

    from starVLA.fast import frozen

    def framework(backbone, decay=1e-8, lrs=(2.5e-5, 1e-4)):
        fw = torch.nn.Module()
        fw.backbone = backbone
        fw.config = OmegaConf.create({"trainer": {"learning_rate": {"base": lrs[0], "action_model": lrs[1]},
                                                  "optimizer": {"weight_decay": decay}}})
        return fw

    fw = framework(_NoGradBackbone())
    assert frozen.apply(fw)
    assert not any(p.requires_grad for m in (fw.backbone.text_encoder, fw.backbone.vae) for p in m.parameters())
    assert all(p.requires_grad for p in fw.backbone.transformer.parameters())
    fw = framework(_GradVaeBackbone())
    assert frozen.apply(fw) and all(p.requires_grad for p in fw.backbone.vae.parameters())  # text encoder only
    assert not frozen.apply(framework(_NoGradBackbone(), decay=1e-2))  # this decay would change the weights
    assert not frozen.apply(framework(_NoGradBackbone(), lrs=("x", 1e-4)))
    for cls, freezes in ((_SpatialFramework, True), (_AliasFramework, False)):  # the framework's own sub-models
        fw = cls()
        fw.config = framework(_NoGradBackbone()).config
        assert frozen.apply(fw) is freezes
        assert all(p.requires_grad is not freezes for p in fw.spatial_model.parameters())
        assert all(p.requires_grad for p in fw.head.parameters())
    fw = _SpatialFramework()  # the runtime guard: a frozen sub-model run with gradients in training fails loudly
    fw.config = framework(_NoGradBackbone()).config
    frozen.apply(fw)
    fw(torch.randn(2, 4)).sum().backward()
    try:
        fw.spatial_model(torch.randn(2, 4))
        raise AssertionError("the guard did not fire")
    except RuntimeError as error:
        assert "frozen_no_grad" in str(error)
    with torch.no_grad():
        fw.eval()
        fw.spatial_model(torch.randn(2, 4))

    # what upstream does to them: DeepSpeed hands AdamW a zero gradient; the result is the same bits
    weights = torch.randn(4096) * 3
    param = torch.nn.Parameter(weights.clone())
    optimizer = torch.optim.AdamW([param], lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-8, fused=True)  # as starVLA builds it
    for _ in range(5):
        param.grad = torch.zeros_like(param)
        optimizer.step()
    assert torch.equal(param.detach(), weights)
    print("ok frozen_no_grad: no_grad-only sub-models frozen (a world model's, a framework's own), one called with "
          "gradients or through an alias kept, "
          "AdamW with a zero gradient and weight decay 1e-8 leaves the weights bitwise unchanged")


def test_text_longest():
    """text_longest on Wan's interface: the upstream _encode_text (called unbound on a stand-in with a tiny random
    UMT5) and the fast one give the same tensor shape, zeros past every instruction, and the kept positions equal up
    to rounding (bitwise here, in fp32 on the CPU); an interface with other text code is left alone."""
    import types

    import torch
    from transformers import AutoTokenizer, UMT5Config, UMT5EncoderModel

    from starVLA.fast import world_model
    from starVLA.model.modules.world_model.Wan2 import _Wan2_Interface

    model_dir = os.path.join(os.environ.get("ASSETS", ""), "models", "Qwen3-VL-4B-Instruct")
    if not os.path.isdir(model_dir):
        print("skip text_longest: no tokenizer under $ASSETS/models")
        return
    tokenizer = AutoTokenizer.from_pretrained(model_dir)  # any right-padding tokenizer serves (Wan's is UMT5's)
    tokenizer.padding_side = "right"
    torch.manual_seed(0)
    encoder = UMT5EncoderModel(UMT5Config(vocab_size=len(tokenizer), d_model=32, d_kv=8, d_ff=64,
                                          num_layers=2, num_heads=4, dropout_rate=0.1)).eval()
    stand_in = types.SimpleNamespace(tokenizer=tokenizer, text_encoder=encoder)
    instructions = ["pick up the black bowl", "open the top drawer of the cabinet and put the bowl inside it"]
    upstream = _Wan2_Interface._encode_text(stand_in, instructions, max_length=64)

    class Wan(_Wan2_Interface):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.tokenizer, self.text_encoder = tokenizer, encoder

    wan = Wan()
    assert world_model.text_longest(wan)
    fast = wan._encode_text(instructions, max_length=64)
    assert fast.shape == upstream.shape and fast.dtype == upstream.dtype
    lengths = tokenizer(instructions, return_attention_mask=True)["attention_mask"]
    for row, mask in enumerate(lengths):
        assert not fast[row, len(mask):].any()
    assert torch.allclose(fast.float(), upstream.float(), atol=1e-2, rtol=0), (fast.float() - upstream.float()).abs().max()
    encoder.train()  # active dropout: upstream's encoding, with upstream's random draws
    torch.manual_seed(3)
    upstream_train = _Wan2_Interface._encode_text(stand_in, instructions, max_length=64)
    torch.manual_seed(3)
    assert torch.equal(wan._encode_text(instructions, max_length=64), upstream_train)
    encoder.eval()

    class Other(torch.nn.Module):
        tokenizer = text_encoder = None

        def _encode_text(self, instructions, max_length=512):
            return None

    assert not world_model.text_longest(Other())
    print(f"ok text_longest: upstream with active dropout; in eval mode same shape and zeros, largest difference {(fast.float() - upstream.float()).abs().max():.1e}")


def test_adamw_compiled():
    """The written-out AdamW update follows torch.optim.AdamW to rounding over several steps (eager here; on the GPU it
    is compiled), and the path does not apply to anything but a fused torch AdamW."""
    import torch

    from starVLA.fast import optimizer

    lr, betas, eps, decay = 2.5e-5, (0.9, 0.95), 1e-8, 1e-8
    torch.manual_seed(0)
    reference = torch.nn.Parameter(torch.randn(4096) * 0.02)
    ours, m, v, step = reference.detach().clone(), torch.zeros(4096), torch.zeros(4096), torch.zeros(())
    adamw = torch.optim.AdamW([reference], lr=lr, betas=betas, eps=eps, weight_decay=decay)
    for _ in range(5):
        gradient = torch.randn(4096) * 1e-3
        reference.grad = gradient.clone()
        adamw.step()
        step += 1
        t = step.double()
        optimizer._adamw(ours, gradient, m, v, 1 - lr * decay, betas[0], betas[1], lr / (1 - betas[0] ** t),
                         (1 - betas[1] ** t).sqrt(), eps)
    assert ((ours - reference.detach()).abs() / reference.detach().abs().clamp_min(1e-30)).max() < 1e-5
    assert not optimizer.apply(object())
    print("ok adamw_compiled: the update follows torch's AdamW to rounding over 5 steps")


def test_condition_once():
    _in_subprocess("condition_once")


def test_selection():
    from starVLA import fast

    from starVLA.fast import _versions
    eligible = {n for n in fast.FAST_PATHS if _versions.allowed(n)}
    saved = dict(os.environ)
    try:
        for var in [v for v in os.environ if v.startswith("STARVLA_")]:
            del os.environ[var]
        assert fast.selection() == frozenset()
        os.environ["STARVLA_FAST"] = "exact"
        assert fast.selection() == fast.LEVELS["exact"] & eligible and not fast.enabled("compile_lm") and not fast.enabled("sdpa")
        assert next(iter(fast.FAST_PATHS)) == "sdpa"  # applied before the paths that are written for SDPA
        assert not fast.enabled("reduce_to_owner")
        os.environ["STARVLA_FAST"] = "all"
        assert not fast.enabled("tf32") and not fast.enabled("openpi_sdpa")  # precision settings: level "max" or by name
        assert not fast.enabled("reduce_to_owner")  # by name only
        os.environ["STARVLA_FAST"] = "all,tf32"
        assert fast.enabled("tf32") and fast.enabled("compile_lm") and not fast.enabled("openpi_sdpa")
        os.environ["STARVLA_FAST"] = "max"
        assert fast.selection() == (fast.LEVELS["all"] | {"tf32", "openpi_sdpa"}) & eligible and not fast.enabled("reduce_to_owner")
        os.environ["STARVLA_FAST"] = "all,-worker_prep"
        assert fast.enabled("compile_vision") and not fast.enabled("worker_prep")
        assert fast.enabled("vision_attn_relaxed") == ("vision_attn_relaxed" in eligible)
        assert "vision_attn_relaxed" not in fast.LEVELS["exact"]
        os.environ["STARVLA_FAST"] = "off"
        os.environ["STARVLA_BATCHED_VISION_ATTN"] = "1"  # variable of the first release
        assert fast.selection() == frozenset({"vision_attn"}) & eligible
        # the nine variables of the first release select the paths they named (nothing relaxed)
        first_release = ("PREP_IN_WORKERS", "SKIP_LM_HEAD", "FAST_ATTN_MASK", "BATCHED_VISION_ATTN", "VISION_POS_CACHE",
                         "DS_FUSED_GRAD_NORM", "COMPILE_LM", "DS_PLAIN_ALLREDUCE", "COMPILE_VISION")
        for name in first_release:
            os.environ["STARVLA_" + name] = "1"
        assert fast.selection() == (frozenset(n for n, p in fast.FAST_PATHS.items() if p.legacy) - {"reduce_to_owner"}) & eligible
        for name in ("COMPILE_LM", "COMPILE_VISION"):
            del os.environ["STARVLA_" + name]
        assert fast.selection() == frozenset(n for n in fast.LEVELS["exact"] if fast.FAST_PATHS[n].legacy) & eligible
        # a former fast path: its name and its variable are accepted and select nothing
        os.environ["STARVLA_FAST"] = "exact,grad_norm"
        assert "grad_norm" not in fast.FAST_PATHS and fast.selection() == fast.LEVELS["exact"] & eligible
        os.environ["STARVLA_FAST"] = "nonsense"
        try:
            fast.selection()
        except ValueError:
            pass
        else:
            raise AssertionError("unknown entry accepted")
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _in_subprocess(family):
    # the vision patches are installed on transformers classes for the life of the process: one process per family
    result = subprocess.run([sys.executable, __file__, family], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout.strip())


def test_qwen3_vl_bitwise():
    _in_subprocess("qwen3")


def test_qwen3_5_bitwise():
    """Qwen3.5 needs transformers 5 (run with that environment); skipped on upstream's pinned 4.57. It
    runs in a process without flash-linear-attention (its Triton kernels need GPU tensors; the tiny models are on the
    CPU), on transformers' torch path."""
    try:
        import transformers.models.qwen3_5  # noqa: F401
    except ImportError:
        print("skipped qwen3_5: this transformers has no Qwen3.5")
        return
    if "fla" in sys.modules and sys.modules["fla"] is None:  # the tiny models run on the CPU
        _check("qwen3_5")
        _check_no_training_cache()
    else:
        _in_subprocess("qwen3_5_torch")


def _check_no_training_cache():
    """compile_lm's use_cache=False for training forwards of a linear-attention language model: the same hidden states,
    no cache built while gradients are on, the cache kept without them."""
    import torch

    from starVLA.fast import compile as regional

    model = _tiny("qwen3_5").train()
    assert not regional.apply_lm(SimpleNamespace(model=model))  # linear-attention layers: compile_lm leaves it alone
    lm = model.model.language_model
    ids = torch.randint(5, 140, (2, 9))
    with_cache = lm(input_ids=ids, use_cache=True)
    regional._no_training_cache(lm)
    out = lm(input_ids=ids, use_cache=True)
    assert with_cache.cache is not None and out.cache is None
    assert torch.equal(out.last_hidden_state, with_cache.last_hidden_state)
    with torch.no_grad():
        assert lm(input_ids=ids, use_cache=True).cache is not None
    print("ok qwen3_5 training forwards without a cache: same hidden states")


def test_qwen2_5_vl_bitwise():
    _in_subprocess("qwen2_5")


def test_flash_attention_backbone():
    _in_subprocess("flash")


def test_worker_prep():
    """Needs real processors: STARVLA_TEST_VLMS=<dir of Qwen3-VL-4B-Instruct>,<dir of Qwen2.5-VL-3B-Instruct>."""
    model_dirs = [d for d in os.environ.get("STARVLA_TEST_VLMS", "").split(",") if d]
    if not model_dirs:
        print("skipped worker_prep: STARVLA_TEST_VLMS is not set")
    for model_dir in model_dirs:
        _in_subprocess(model_dir)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if len(sys.argv) > 1:
        if os.path.isdir(sys.argv[1]):
            _check_worker_prep(sys.argv[1])
        else:
            if sys.argv[1] == "qwen3_5_torch":
                sys.modules["fla"] = None  # transformers then uses its torch implementation of the linear attention
                test_qwen3_5_bitwise()
                sys.exit(0)
            {"flash": _check_flash_attention, "condition_once": _check_condition_once}.get(
                sys.argv[1], lambda: _check(sys.argv[1]))()
    else:
        test_selection()
        print("ok selection")
        test_qwen3_vl_bitwise()
        test_qwen2_5_vl_bitwise()
        test_qwen3_5_bitwise()
        test_flash_attention_backbone()
        test_condition_once()
        test_cast_while_flattening()
        test_plain_allreduce()
        test_compile_fallbacks()
        test_adamw_compiled()
        test_other_backbones()
        test_gemma4_sdpa()
        test_minicpm_v_sdpa()
        test_frozen_no_grad()
        test_text_longest()
        test_worker_prep()
        test_worker_prep_framework()
        test_video_prep()
