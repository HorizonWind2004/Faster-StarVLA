"""Regression tests for the 15 defects an independent CPU review (Codex, on c3d0016) confirmed in the starVLA.fast
paths. Each test is derived from the reviewer's reproduction script, states what it guards, failed on c3d0016 and
passes after its fix. Every check runs in its own process (several fast paths patch transformers classes or module
functions for the life of a process), on tiny CPU models, in seconds.

    python tests/test_fast_regressions.py          # all of them; or: pytest tests/test_fast_regressions.py
    python tests/test_fast_regressions.py 15       # one of them, in this process
"""
import copy
import os
import subprocess
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

CHECKS = {}


def check(number):
    def register(function):
        CHECKS[str(number)] = function
        return function

    return register


def _tiny(family):
    from test_fast_paths import _tiny as tiny

    return tiny(family)


def _inputs(model, grids):
    from test_fast_paths import _inputs as inputs

    return inputs(model, grids)


def _deepspeed_engine(module, zero=True):
    """What the trainer's engine hook gets under DeepSpeed (classes named and placed as DeepSpeed's own): an engine
    whose optimizer is a ZeRO optimizer, or (zero=False) the client's torch AdamW, as DeepSpeed without ZeRO steps it."""

    class DeepSpeedEngine(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

    class DeepSpeedZeroOptimizer:
        pass

    DeepSpeedEngine.__module__ = "deepspeed.runtime.engine"
    DeepSpeedZeroOptimizer.__module__ = "deepspeed.runtime.zero.stage_1_and_2"
    engine = DeepSpeedEngine(module)
    engine.optimizer = DeepSpeedZeroOptimizer() if zero else torch.optim.AdamW(module.parameters())
    return engine


class _JointFramework(torch.nn.Module):  # PI0's structure: a joint-layer method on the class
    def __init__(self):
        super().__init__()
        self.vlm = torch.nn.Module()
        self.vlm.language_model = torch.nn.Module()
        self.vlm.language_model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
        self.vlm.vision_tower = torch.nn.Module()
        self.vlm.vision_tower.vision_model = torch.nn.Module()
        self.vlm.vision_tower.vision_model.encoder = torch.nn.Module()
        self.vlm.vision_tower.vision_model.encoder.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])

    def forward_shared_gemma_layer(self, x):
        return x


@check("13b")
def _openpi_compile_follows_the_engine():
    """#13, round 2: openpi_compile must not stay in effect once it is known that no DeepSpeed engine steps the model:
    STARVLA_DISABLE_DEEPSPEED=1 set after the path was installed (the next framework hook removes the compiled
    layers), or the trainer's engine hook given a model that is not a DeepSpeed engine. On 0327444 a late flag made
    the hook report "not applicable" while the compiled joint layer stayed installed (and gave AdamW zero
    gradients to decay: a weight change of 6.2e-6 on a tiny PI0)."""
    from starVLA import fast
    from starVLA.fast import compile as regional
    from starVLA.fast import openpi

    framework = _JointFramework

    def compiled(model):
        layer = model.vlm.vision_tower.vision_model.encoder.layers[0]
        return [regional.compiled(o, n) is not None
                for o, n in ((model, "forward_shared_gemma_layer"), (layer, "forward"))]

    saved = os.environ.pop("STARVLA_DISABLE_DEEPSPEED", None)
    try:
        model = framework()
        assert openpi.compile_layers(model) and compiled(model) == [True, True]
        os.environ["STARVLA_DISABLE_DEEPSPEED"] = "1"
        assert not openpi.compile_layers(model) and compiled(model) == [False, False], compiled(model)
        os.environ.pop("STARVLA_DISABLE_DEEPSPEED")
        model = framework()
        assert openpi.compile_layers(model) and compiled(model) == [True, True]
        fast.accelerate_engine(model)  # the trainer's hook with a plain module: no DeepSpeed engine
        assert compiled(model) == [False, False], compiled(model)
    finally:
        os.environ.pop("STARVLA_DISABLE_DEEPSPEED", None)
        if saved is not None:
            os.environ["STARVLA_DISABLE_DEEPSPEED"] = saved


# ------------------------------------------------------------------------------------------------------------------ #14
class _WordTokenizer:
    """Enough of a tokenizer for Wan's _encode_text: one id per word, right padding, attention mask."""

    def __call__(self, texts, padding, max_length, truncation, add_special_tokens, return_attention_mask,
                 return_tensors):
        from transformers import BatchEncoding

        ids = [[3 + sum(map(ord, word)) % 60 for word in text.split()][:max_length] + [1] for text in texts]
        length = max_length if padding == "max_length" else max(map(len, ids))
        mask = [[1] * len(row) + [0] * (length - len(row)) for row in ids]
        ids = [row + [0] * (length - len(row)) for row in ids]
        return BatchEncoding({"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)})


@check(14)
def _text_longest_sees_every_training_module():
    """#14: text_longest may shorten the text encoder's input only when no module of the encoder can draw random
    numbers: an encoder in eval mode with its dropout modules (Monte Carlo dropout) or attention modules (UMT5's
    functional attention dropout) switched back to training must run upstream's encoding, with the same output
    and generator state. On c3d0016 the guard read the parent's training flag only: the output differed by 3.9."""
    from transformers import UMT5Config, UMT5EncoderModel

    from starVLA.fast import world_model
    from starVLA.model.modules.world_model.Wan2 import _Wan2_Interface

    torch.manual_seed(0)
    encoder = UMT5EncoderModel(UMT5Config(vocab_size=64, d_model=32, d_kv=8, d_ff=64, num_layers=1, num_heads=4,
                                          dropout_rate=0.2))

    class Wan(_Wan2_Interface):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.tokenizer, self.text_encoder = _WordTokenizer(), encoder

    wan = Wan()
    instructions = ["pick up the cup", "move the red bowl next to the plate"]
    switched = {"dropout": lambda m: isinstance(m, torch.nn.Dropout),
                "attention": lambda m: type(m).__name__ == "UMT5Attention"}
    references = {}
    for name, which in switched.items():  # upstream's encoding, before the path is installed
        encoder.eval()
        for module in encoder.modules():
            if which(module):
                module.train()
        torch.manual_seed(123)
        references[name] = (wan._encode_text(instructions, max_length=64), torch.get_rng_state())
    assert world_model.text_longest(wan)
    for name, which in switched.items():
        encoder.eval()
        for module in encoder.modules():
            if which(module):
                module.train()
        assert not encoder.training
        torch.manual_seed(123)
        out = wan._encode_text(instructions, max_length=64)
        assert torch.equal(out, references[name][0]) and torch.equal(torch.get_rng_state(), references[name][1]), name
    encoder.eval()  # the whole encoder in eval mode: the path applies (the shorter input changes rounding only)
    torch.manual_seed(123)
    expected = _Wan2_Interface._encode_text(SimpleNamespace(tokenizer=wan.tokenizer, text_encoder=encoder),
                                            instructions, max_length=64)
    assert torch.allclose(wan._encode_text(instructions, max_length=64).float(), expected.float(), atol=1e-2)


# ------------------------------------------------------------------------------------------------------------------ #15
@check(15)
def _compiled_dropout_draws_eager_masks():
    """#15: compile_lm (and every other compiled backbone / framework path) must draw dropout masks from eager's
    generator (Inductor's fallback_random), as compile_head already did: a language model configured with dropout
    then gets the same masks, outputs and generator state as without the path. On c3d0016 only the action heads had
    the option, and a compiled language-model layer with dropout gave other outputs for the same seed."""
    from starVLA.fast import compile as regional

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear, self.dropout = torch.nn.Linear(16, 16), torch.nn.Dropout(0.2)

        def forward(self, x):
            return self.dropout(self.linear(x)) + x

    def backbone():
        torch.manual_seed(0)
        vlm = SimpleNamespace(model=torch.nn.Module())
        vlm.model.model = torch.nn.Module()
        vlm.model.model.language_model = torch.nn.Module()
        vlm.model.model.language_model.layers = torch.nn.ModuleList([Layer()]).train()
        return vlm

    def step(vlm):
        layer = vlm.model.model.language_model.layers[0]
        x = torch.randn(5, 16, generator=torch.Generator().manual_seed(1), requires_grad=True)
        torch.manual_seed(123)
        out = layer(x)
        out.square().sum().backward()
        return out.detach(), x.grad, layer.linear.weight.grad, torch.get_rng_state()

    reference, compiled = backbone(), backbone()
    assert regional.apply_lm(compiled)
    for a, b in zip(step(reference), step(compiled)):
        assert torch.allclose(a.float(), b.float(), atol=1e-5, rtol=1e-5), "compiled dropout drew other masks"
    assert torch.equal(step(reference)[3], step(compiled)[3]), "the generator ends in another state"


# ------------------------------------------------------------------------------------------------------------------- #1
@check(1)
def _vision_attn_under_gradient_checkpointing():
    """#1: vision_attn must not batch vision layers whose forward a gradient checkpoint recomputes in the backward:
    transformers' non-reentrant checkpointing enabled before or after the path was installed, and a torch
    checkpoint wrapped around the blocks by hand, must give upstream's gradients bit for bit (and say so in the log),
    while the same model without checkpointing still batches. On c3d0016 the backward raised CheckpointError (the
    recomputation lost the layout and saved tensors of other shapes)."""
    import functools

    import torch.utils.checkpoint
    from test_fast_paths import _vision_attention_calls

    from starVLA.fast import vision_attn, _versions

    admitted = _versions.allowed("vision_attn")

    def step(model, inputs):
        model.zero_grad()
        model(**inputs, output_hidden_states=True, use_cache=False).hidden_states[-1].square().mean().backward()
        return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    def same(a, b):
        return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)

    for order in ("before", "after"):  # transformers' checkpointing enabled before / after the path is installed
        model = _tiny("qwen3").train()
        inputs = _inputs(model, [(4, 4)] * 4)
        reference = copy.deepcopy(model)
        reference.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        expected = step(reference, inputs)
        if order == "before":
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        assert vision_attn.apply(SimpleNamespace(model=model)) == admitted
        if order == "after":
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        assert same(step(model, inputs), expected), order

    model = _tiny("qwen3").train()  # a torch checkpoint around each vision block, outside transformers' flag
    inputs = _inputs(model, [(4, 4)] * 4)
    expected = step(copy.deepcopy(model), inputs)
    assert vision_attn.apply(SimpleNamespace(model=model)) == admitted
    batched = _vision_attention_calls(model, inputs)
    for block in model.model.visual.blocks:
        block.forward = functools.partial(torch.utils.checkpoint.checkpoint, type(block).forward.__get__(block),
                                          use_reentrant=False)
    assert same(step(model, inputs), expected), "manual checkpoint"
    for block in model.model.visual.blocks:
        del block.forward
    upstream_calls = _vision_attention_calls(_tiny("qwen3"), inputs)
    assert (batched < upstream_calls) if admitted else (batched == upstream_calls)


# ------------------------------------------------------------------------------------------------------------------- #2
def _dit():
    from starVLA.model.modules.action_model.flow_matching_head.cross_attention_dit import DiT

    return DiT(num_attention_heads=2, attention_head_dim=8, output_dim=8, num_layers=1, dropout=0.0,
               cross_attention_dim=12).double().train()


class _MarkingFramework(torch.nn.Module):  # a framework whose forward marks its repeated conditioning
    marks_repeated_condition = True

    def __init__(self, dit):
        super().__init__()
        self.dit = dit

    def forward(self, *args, **kwargs):
        return self.dit(*args, **kwargs)


@check(2)
def _condition_once_needs_a_stated_repeat():
    """#2: condition_once may project only conditioning that its framework states is R copies of the same rows
    (repeat_condition); conditioning whose rows merely have equal values (independent leaves, per-sample trainable
    conditions) must get exact upstream gradients, and so must a marked tensor changed in place or made a leaf
    after it was marked. A framework that does not mark its conditioning reports the path as not applicable. On
    c3d0016 rows were merged because their values were equal: the gradient of the second half of an independent
    condition became zero (reference norm 0.0191)."""
    from starVLA.fast import condition_once

    def repeat_condition(states, repeats):  # c3d0016 has no repeat_condition: the plain repeat there
        mark = getattr(condition_once, "repeat_condition", None)
        return mark(states, repeats) if mark else states.repeat(repeats, 1, 1)

    torch.manual_seed(0)
    reference, patched = _dit(), _dit()
    patched.load_state_dict(reference.state_dict())
    x, t = torch.randn(4, 3, 16, dtype=torch.double), torch.arange(4)

    class Unmarked(torch.nn.Module):
        def __init__(self, dit):
            super().__init__()
            self.dit = dit

        def forward(self, *args, **kwargs):
            return self.dit(*args, **kwargs)

    def run(model, condition, leaf):
        model.zero_grad()
        leaf.grad = None
        y = model(x, condition, timestep=t, return_pre_output=True)
        y.square().mean().backward()
        return y.detach(), leaf.grad.clone(), {n: p.grad.clone() for n, p in model.named_parameters()
                                                if p.grad is not None}

    def independent():  # equal halves, one leaf: four independent rows
        return torch.randn(2, 5, 12, dtype=torch.double).repeat(2, 1, 1).detach().requires_grad_()

    def changed_in_place():  # marked, then changed in place: no longer two copies of one variable
        base = torch.randn(2, 5, 12, dtype=torch.double, requires_grad=True)
        condition = repeat_condition(base, 2)
        condition.add_(0.0)
        return base, condition

    def made_a_leaf():  # marked without gradients, then made a leaf of its own
        condition = repeat_condition(torch.randn(2, 5, 12, dtype=torch.double), 2)
        return condition, condition.requires_grad_()

    makers = (lambda: (lambda c: (c, c))(independent()), changed_in_place, made_a_leaf)
    expected = []
    for make in makers:  # before the path is installed anywhere (c3d0016 patched the DiT class)
        torch.manual_seed(1)
        expected.append(run(reference, *reversed(make())))
    assert condition_once.apply(_MarkingFramework(patched)) and condition_once.apply(_MarkingFramework(patched))
    for make, expected in zip(makers, expected):
        torch.manual_seed(1)
        leaf, condition = make()
        got = run(patched, condition, leaf)
        assert torch.equal(got[0], expected[0]) and torch.equal(got[1], expected[1]), "conditioning gradients changed"
        assert got[2].keys() == expected[2].keys() and all(torch.equal(got[2][k], expected[2][k]) for k in got[2])
    assert not condition_once.apply(Unmarked(_dit())), "applied to a framework that does not state its repeats"

    # a stated repeat is projected once, with the gradients of the default to rounding
    projected = []
    to_k = patched.transformer_blocks[0].attn1.to_k

    class Rows(torch.overrides.TorchFunctionMode):  # observes the projection without a hook (which would decline)
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.nn.functional.linear and len(args) > 1 and args[1] is to_k.weight:
                projected.append(args[0].shape)
            return func(*args, **(kwargs or {}))

    base = torch.randn(2, 5, 12, dtype=torch.double)
    results = []
    for model in (reference, patched):
        leaf = base.clone().requires_grad_()
        with Rows():
            results.append(run(model, repeat_condition(leaf, 2), leaf))
    assert all(torch.allclose(a, b, atol=1e-12, rtol=1e-10) for a, b in zip(results[0][:2], results[1][:2]))
    assert projected and projected[0][0] == 2  # the key projection ran on the first copy only


@check("2b")
def _condition_once_mark_follows_the_graph_node():
    """#2, round 2: a repeat_condition mark must stop holding whenever the tensor stops being the repeat's graph node
    or its storage: detach_() + requires_grad_() (an independent leaf with the same version), `.data =` / set_(),
    retain_grad() or a gradient hook (per-copy gradients observed), an in-place change seen by a projection called
    directly. Each such tensor must get upstream's outputs and gradients. On 0327444 the mark survived
    detach_().requires_grad_() and the second half's gradient became zero (difference 1.15), and a projection called
    directly trusted a mark the tensor no longer deserved (difference 2.97)."""
    from starVLA.fast import condition_once
    from starVLA.fast.condition_once import repeat_condition

    torch.manual_seed(4)
    reference, patched = _dit(), _dit()
    patched.load_state_dict(reference.state_dict())
    assert condition_once.apply(_MarkingFramework(patched))
    x, t = torch.randn(4, 3, 16, dtype=torch.double), torch.arange(4)

    def detached_leaf(z):
        z.detach_().requires_grad_()
        return z

    def data_assigned(z):
        z.data = torch.randn_like(z)
        return z

    def set_storage(z):
        with torch.no_grad():
            z.set_(torch.randn_like(z))
        return z

    def retained(z):
        z.retain_grad()
        return z

    def hooked(z):
        z.register_hook(lambda g: g)
        return z

    for change in (detached_leaf, data_assigned, set_storage, retained, hooked):
        base = torch.randn(2, 5, 12, dtype=torch.double, requires_grad=True)
        z = change(repeat_condition(base, 2))
        leaf = z if z.is_leaf else base
        results = []
        for model in (reference, patched):
            model.zero_grad()
            leaf.grad = z.grad = None
            y = model(x, z, timestep=t, return_pre_output=True)
            y.square().sum().backward(retain_graph=True)
            results.append((y.detach(), leaf.grad.clone(), z.grad.clone() if z.retains_grad else None))
        (y0, g0, r0), (y1, g1, r1) = results
        assert torch.equal(y0, y1) and torch.equal(g0, g1), change.__name__
        assert (r0 is None) == (r1 is None) and (r0 is None or torch.equal(r0, r1)), change.__name__

    z = repeat_condition(torch.randn(2, 5, 12, dtype=torch.double), 2)
    with torch.no_grad():
        z[2:].add_(3)
    projection = patched.transformer_blocks[0].attn1.to_k
    assert torch.equal(projection(z), torch.nn.functional.linear(z, projection.weight, projection.bias))


# ------------------------------------------------------------------------------------------------------------------- #3
class _OneLayer(torch.nn.Module):  # module level: picklable
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(3, 3, bias=False)])

    def forward(self, x):
        return self.layers[0](x)


@check(3)
def _compiled_copy_uses_its_own_weights():
    """#3: a deep copy (or unpickled copy) of a model whose layers compile_lm replaced must compute with its own
    weights, with and without gradients, and the model must stay picklable. On c3d0016 the replaced forwards were
    closures over the original's bound methods: the copy returned the original's outputs, and torch.save failed."""
    import io
    import pickle

    from starVLA.fast import compile as regional

    torch.manual_seed(0)
    model = _OneLayer()
    assert regional._apply(SimpleNamespace(model=model), ("model.layers",))
    x = torch.ones(1, 3, requires_grad=True)
    for twin in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        with torch.no_grad():
            twin.layers[0].weight.zero_()
            assert twin(x).abs().max() == 0, "the copy computed with the original's weights (no_grad)"
        assert twin(x).abs().max() == 0, "the copy computed with the original's weights (compiled, with gradients)"
        assert model(x).abs().max() > 0
    torch.save(model, io.BytesIO())

    real = _tiny("qwen3")
    inputs = _inputs(real, [(4, 4)] * 4)
    assert regional.apply_lm(SimpleNamespace(model=real))
    twin = copy.deepcopy(real)
    with torch.no_grad():
        for p in twin.parameters():
            p.zero_()
        assert twin(**inputs, use_cache=False).logits.abs().max() == 0, "Qwen3-VL copy used the original's weights"
    torch.save(real, io.BytesIO())


# ------------------------------------------------------------------------------------------------------------------ #12
@check(12)
def _compiled_forward_keeps_its_signature():
    """#12: after compile_lm the model's forward (and each compiled layer's) must report the signature of the forward
    it replaces: transformers' generate() reads it to decide which inputs to build, and Qwen2.5-VL's
    prepare_inputs_for_generation indexes position_ids. On c3d0016 the wrapper reported (*args, **kwargs) and
    generate() raised TypeError."""
    import inspect

    from starVLA.fast import compile as regional

    model = _tiny("qwen2_5").eval()
    inputs = _inputs(model, [(4, 4)] * 4)
    signature = inspect.signature(model.forward)
    with torch.no_grad():
        reference = model.generate(**inputs, max_new_tokens=2, do_sample=False)
    assert regional.apply_lm(SimpleNamespace(model=model))
    assert inspect.signature(model.forward) == signature, inspect.signature(model.forward)
    layer = model.model.language_model.layers[0]
    assert inspect.signature(layer.forward) == inspect.signature(type(layer).forward.__get__(layer))
    with torch.no_grad():
        assert torch.equal(model.generate(**inputs, max_new_tokens=2, do_sample=False), reference)


# ------------------------------------------------------------------------------------------------------------------- #5
@check(5)
def _condition_once_in_two_threads():
    """#5: two action DiTs whose forwards interleave in two threads (one with repeated, one with independent
    conditioning; the second forward runs entirely while the first is between its key projection's pre-hook and the
    projection) must each compute what they compute alone. On c3d0016 the repetition was process-global state that
    the second forward reset: the first then failed with a shape error."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from starVLA.fast import condition_once

    def repeat_condition(states, repeats):  # c3d0016 has no repeat_condition: the plain repeat there
        mark = getattr(condition_once, "repeat_condition", None)
        return mark(states, repeats) if mark else states.repeat(repeats, 1, 1)

    torch.manual_seed(0)
    a, b = _dit(), _dit()
    x, t = torch.randn(4, 3, 16, dtype=torch.double), torch.arange(4)
    base, other = torch.randn(2, 5, 12, dtype=torch.double), torch.randn(4, 5, 12, dtype=torch.double)
    alone = [m(x, c, timestep=t, return_pre_output=True) for m, c in ((a, base.repeat(2, 1, 1)), (b, other))]
    for model, condition in ((a, repeat_condition(base, 2)), (b, other)):
        assert condition_once.apply(_MarkingFramework(model))
        model(x, condition, timestep=t, return_pre_output=True)  # c3d0016 installed its hooks in the first forward

    entered, done = threading.Event(), threading.Event()

    def pause(module, args):
        entered.set()
        assert done.wait(15), "scheduling timed out"

    hook = a.transformer_blocks[0].attn1.register_forward_pre_hook(pause)  # not on a projection (would decline)
    try:
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(lambda: a(x, repeat_condition(base, 2), timestep=t, return_pre_output=True))
            assert entered.wait(15)
            try:
                second = pool.submit(lambda: b(x, other, timestep=t, return_pre_output=True)).result()
            finally:
                done.set()
            first = first.result()
    finally:
        hook.remove()
    assert torch.allclose(first, alone[0], atol=1e-12) and torch.equal(second, alone[1])


# ------------------------------------------------------------------------------------------------------------------- #6
class _PrefixVLM(torch.nn.Module):  # module level: picklable
    def __init__(self):
        super().__init__()
        self.proj, self.emb = torch.nn.Linear(4, 4), torch.nn.Embedding(16, 4)

    def embed_image(self, x):
        return self.proj(x)

    def embed_language_tokens(self, x):
        return self.emb(x)


def _prefix_framework():
    from starVLA.model.framework.VLM4A.PI0 import PI0

    class Framework(torch.nn.Module):  # PI0's own embed_prefix on a tiny VLM
        embed_prefix = PI0.embed_prefix

        def __init__(self):
            super().__init__()
            self.vlm, self.image_keys = _PrefixVLM(), ("a", "b")

    return Framework


# ------------------------------------------------------------------------------------------------------------------- #7
@check(7)
def _vision_pos_follows_its_rotary_buffer():
    """#7: vision_pos's rotary tables must be rebuilt when the rotary buffer they are made from changes: after a dtype
    round trip (model.bfloat16().float(), which quantizes inv_freq) or an in-place change, hidden states and
    gradients stay bitwise identical to upstream's. On c3d0016 the table cached in fp32 before the round trip was
    reused (hidden states differed by 9.7e-8, an exact-level violation)."""
    from starVLA.fast import vision_pos

    model = _tiny("qwen3").train()
    reference = copy.deepcopy(model)
    inputs = _inputs(model, [(4, 4)] * 4)

    def step(m):
        m.zero_grad()
        hidden = m(**inputs, output_hidden_states=True, use_cache=False).hidden_states[-1]
        hidden.square().mean().backward()
        return hidden.detach(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}

    def same(a, b):
        return torch.equal(a[0], b[0]) and a[1].keys() == b[1].keys() and all(torch.equal(a[1][k], b[1][k]) for k in a[1])

    assert vision_pos.apply(SimpleNamespace(model=model))
    step(model)  # tables cached in fp32
    for m in (model, reference):
        m.bfloat16().float()
    assert same(step(model), step(reference)), "a table of the old rotary buffer was used after a dtype round trip"
    for m in (model, reference):
        with torch.no_grad():
            m.model.visual.rotary_pos_emb.inv_freq.mul_(1.5)
    assert same(step(model), step(reference)), "a table of the old rotary buffer was used after an in-place change"


# ------------------------------------------------------------------------------------------------------------------- #8
@check(8)
def _vision_paths_per_model():
    """#8: the vision paths patch transformers classes once, but each model must keep its own selection: a model
    that selected nothing runs upstream's vision attention (one call per image) and position code after another
    model selected vision_attn_relaxed / vision_pos, and an exact vision_attn on a third model (another family) still
    runs its bitwise probe. On c3d0016 the off model's vision attention calls dropped from 8 to 2, and the relaxed
    path had replaced the probe for the whole process."""
    from test_fast_paths import _vision_attention_calls

    from starVLA import fast
    from starVLA.fast import _versions
    admitted = _versions.allowed("vision_attn")
    from starVLA.model.modules.vlm import monkey_patch

    a, b = _tiny("qwen3"), _tiny("qwen3")
    b.config.text_config.use_cache = False
    inputs = _inputs(b, [(4, 4)] * 4)
    reference = _vision_attention_calls(b, inputs)
    saved = os.environ.get("STARVLA_FAST")
    try:
        os.environ["STARVLA_FAST"] = "vision_attn_relaxed,vision_pos"
        assert set(fast._run("backbone", SimpleNamespace(model=a))[0]) == ({"vision_attn_relaxed", "vision_pos"} & fast.selection())
        os.environ["STARVLA_FAST"] = "off"
        fast._run("backbone", SimpleNamespace(model=b))
        assert _vision_attention_calls(b, inputs) == reference, "the off model's vision attention was batched"
        assert "rot_pos_emb" not in b.model.visual.__dict__.get("_starvla_tables", {}), "the off model memoized"
        calls = _vision_attention_calls(a, _inputs(a, [(4, 4)] * 4))
        assert (calls < reference) if admitted else (calls == reference)
        c = _tiny("qwen2_5")
        os.environ["STARVLA_FAST"] = "vision_attn"
        assert fast._run("backbone", SimpleNamespace(model=c))[0] == (["vision_attn"] if admitted else [])
        monkey_patch.decisions.clear()
        _vision_attention_calls(c, _inputs(c, [(4, 4)] * 4))
        assert bool(monkey_patch.decisions) == admitted, "probe runs exactly when the path is admitted"
    finally:
        os.environ.pop("STARVLA_FAST", None)
        if saved is not None:
            os.environ["STARVLA_FAST"] = saved


# ------------------------------------------------------------------------------------------------------------------- #9
@check(9)
def _openpi_sdpa_per_module_in_threads():
    """#9: with openpi_sdpa, which attention an OpenPI attention module runs must depend on whether its framework
    selected the path, not on which forwards happen to be in flight: two frameworks whose forwards interleave in two
    threads (one with the path, one without) each get their own attention throughout, and nothing is left behind.
    On c3d0016 the path swapped the modeling modules' global functions during a forward: the second of two
    interleaved forwards ran eager attention, and the SDPA function stayed installed after both had returned."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from starVLA.fast import openpi
    from starVLA.model.modules.vlm.openpi_transformers.siglip import modeling_siglip as siglip

    class Attention(torch.nn.Module):  # stands for an attention module of the SigLIP modeling module
        training = False

    Attention.__module__ = siglip.__name__
    a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()
    q = torch.randn(2, 2, 3, 4)

    class Framework(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = Attention()

        def forward_shared_gemma_layer(self):
            pass

        def forward(self, which):
            if which == "a":
                a_in.set()
                assert b_in.wait(15)
            else:
                b_in.set()
                assert a_out.wait(15)
            return siglip.eager_attention_forward(self.attention, q, q, q, None, 0.5)[0]

    with_path, without = Framework(), Framework()
    eager = siglip.eager_attention_forward(without.attention, q, q, q, None, 0.5)[0]
    fused = openpi._sdpa_attention(without.attention, q, q, q, None, 0.5)[0]
    assert openpi.use_sdpa(with_path) and openpi.use_sdpa(with_path)
    for first, second in ((with_path, without), (without, with_path)):
        a_in.clear(), b_in.clear(), a_out.clear()
        with ThreadPoolExecutor(2) as pool:
            fa = pool.submit(first, "a")
            assert a_in.wait(15)
            fb = pool.submit(second, "b")
            out_a = fa.result()
            a_out.set()
            out_b = fb.result()
        for framework, out in ((first, out_a), (second, out_b)):
            assert torch.equal(out, fused if framework is with_path else eager), "another framework's attention"
    assert torch.equal(siglip.eager_attention_forward(without.attention, q, q, q, None, 0.5)[0], eager)
    twin = copy.deepcopy(with_path)  # a copy is the same model: the same attention
    assert torch.equal(siglip.eager_attention_forward(twin.attention, q, q, q, None, 0.5)[0], fused)


# ------------------------------------------------------------------------------------------------------------------ #13
@check(13)
def _openpi_compile_needs_deepspeed():
    """#13: openpi_compile must not apply when the trainer steps a torch optimizer (STARVLA_DISABLE_DEEPSPEED=1): its
    compiled joint layer gives zero gradients where eager autograd gives None (the prefix stream's last MLP), and
    torch's AdamW then decays and keeps state for weights the default step leaves untouched. Under DeepSpeed (which
    zero-fills None gradients itself) it still applies. On c3d0016 it applied in both cases; the reviewer's tiny-PI0
    reproduction showed a weight change of 6.2e-6 and new optimizer state."""
    from starVLA.fast import compile as regional
    from starVLA.fast import openpi

    framework = _JointFramework

    saved = os.environ.get("STARVLA_DISABLE_DEEPSPEED")
    try:
        os.environ["STARVLA_DISABLE_DEEPSPEED"] = "1"
        plain = framework()
        assert not openpi.compile_layers(plain), "openpi_compile applied without DeepSpeed"
        assert not getattr(plain, "_starvla_openpi_gate", None) and regional.compiled(plain, "forward_shared_gemma_layer") is None
        del os.environ["STARVLA_DISABLE_DEEPSPEED"]
        assert openpi.compile_layers(framework())  # the trainer's default: DeepSpeed
    finally:
        os.environ.pop("STARVLA_DISABLE_DEEPSPEED", None)
        if saved is not None:
            os.environ["STARVLA_DISABLE_DEEPSPEED"] = saved


# ----------------------------------------------------------------------------------------------- round 2: new items
@check(22)
def _vision_tables_follow_the_geometry():
    """N22 (round 2): vision_pos's window tables and vision_attn's layouts must follow the vision model's geometry
    (window_size, patch / merge size), which can be changed on the instance: after window_size is doubled, hidden
    states and gradients equal upstream's bit for bit. On 0327444 the window index cached for the old window size
    was reused (hidden states differed by 0.073)."""
    from starVLA.fast import vision_attn, vision_pos

    model = _tiny("qwen2_5").train()
    reference = copy.deepcopy(model)
    inputs = _inputs(model, [(8, 8)] * 4)
    from starVLA.fast import _versions
    assert vision_pos.apply(SimpleNamespace(model=model))
    assert vision_attn.apply(SimpleNamespace(model=model)) == _versions.allowed("vision_attn")

    def step(m):
        m.zero_grad()
        hidden = m(**inputs, output_hidden_states=True, use_cache=False).hidden_states[-1]
        hidden.square().mean().backward()
        return hidden.detach(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}

    step(model)  # tables and layouts cached for the configured window size
    for m in (model, reference):
        m.model.visual.window_size *= 2
    (a, ga), (b, gb) = step(reference), step(model)
    assert torch.equal(a, b) and ga.keys() == gb.keys() and all(torch.equal(ga[k], gb[k]) for k in ga)


@check(20)
def _backbone_registry_holds_models_not_ids():
    """N20 (round 2): the registry of backbones that went through the backbone hook must not take a new model for an
    old one whose address it reuses: a framework's own backbone built after earlier models were collected still gets
    hidden_only. On 0327444 the registry kept bare ids, and a new model at a reused address was skipped silently."""
    import gc

    from starVLA import fast

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Linear(2, 2)

        def forward(self, x, output_hidden_states=False):
            return self.lm_head(x)

    saved = os.environ.get("STARVLA_FAST")
    try:
        os.environ["STARVLA_FAST"] = "off"
        addresses, reused = set(), None
        for _ in range(12):  # until a new model lands at an address the registry saw
            old = [Model() for _ in range(256)]
            addresses |= {id(m) for m in old}
            for m in old:
                fast.accelerate_backbone(SimpleNamespace(model=m))
            del m, old
            gc.collect()
            kept = []
            for _ in range(2048):
                candidate = Model()
                if id(candidate) in addresses:
                    reused = candidate
                    break
                kept.append(candidate)
            del kept
            if reused is not None:
                break
        assert reused is not None, "no address was reused (the check needs one)"
        os.environ["STARVLA_FAST"] = "hidden_only"
        hooked, backbone_hook = [], fast.accelerate_backbone
        fast.accelerate_backbone = lambda vlm: hooked.append(vlm.model) or backbone_hook(vlm)
        try:
            fast.accelerate_framework(SimpleNamespace(model=SimpleNamespace(vlm=reused)))
        finally:
            fast.accelerate_backbone = backbone_hook
        assert hooked == [reused], "the new backbone was taken for a collected one"
    finally:
        os.environ.pop("STARVLA_FAST", None)
        if saved is not None:
            os.environ["STARVLA_FAST"] = saved


@check(21)
def _compile_failures_stay_with_their_cause():
    """N21 / N17 (round 2): only the compiler's own errors make a compiled layer fall back to eager. A wrong input
    raises its error as without the path and leaves compilation on for later calls and for other models of the same
    class; an error raised while the compiled code runs (after random operations) propagates instead of being
    swallowed and retried (which drew the random numbers twice). On 0327444 one bad input disabled compilation of
    every Linear in the process, and an injected runtime error was swallowed and retried (output differed by
    1.25, the random state too)."""
    from starVLA.fast import compile as regional

    model = torch.nn.Linear(4, 4)
    regional._compile_forwards(torch.nn.ModuleList([model]), False, regional.RANDOM_OPTIONS)
    try:
        model(torch.ones(2, 3))
    except RuntimeError:  # the input's error (eager's own, raised by the eager forward the compiler error led to)
        pass
    else:
        raise AssertionError("a wrong input did not raise")
    assert regional.compiled(model).works is None, "a wrong input disabled compilation of this layer"
    model(torch.ones(2, 4))
    assert regional.compiled(model).works is True
    other = torch.nn.Linear(4, 4)
    regional._compile_forwards(torch.nn.ModuleList([other]), False, regional.RANDOM_OPTIONS)
    other(torch.ones(2, 4))
    assert regional.compiled(other).works is True

    fail = [False]

    @torch.compiler.disable
    def callback():
        if fail[0]:
            fail[0] = False
            raise RuntimeError("injected failure after a random operation")

    class Layer(torch.nn.Module):
        def forward(self, x):
            y = torch.nn.functional.dropout(x, p=0.2, training=True)
            callback()
            return y

    layer = Layer()
    regional._compile_forwards(torch.nn.ModuleList([layer]), False, regional.RANDOM_OPTIONS)
    fail[0] = True
    try:
        layer(torch.ones(32, 16, requires_grad=True))
    except RuntimeError as error:
        assert "injected" in str(error)
    else:
        raise AssertionError("the call's error was swallowed and the call retried")


@check(16)
def _explicit_mask_per_thread():
    """N16 (round 2): while a compiled language model's training forward runs in one thread, transformers' SDPA mask
    builder called from another thread (another model, without the path) must behave as upstream: no mask (None) for
    an unpadded batch. On 0327444 the flag that makes the builder return an explicit mask was process-global: the
    other thread got a [2, 1, 4, 4] mask while the compiled forward ran."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from transformers import masking_utils

    from starVLA.fast import compile as regional

    model = _tiny("qwen3")
    assert regional.apply_lm(SimpleNamespace(model=model))
    entered, release = threading.Event(), threading.Event()

    language_model = model.model.language_model.forward

    def holding(*args, **kwargs):  # the language model's forward, held open
        entered.set()
        assert release.wait(20)
        return language_model(*args, **kwargs)

    model.model.language_model.forward = holding  # inside the interface model's forward (the explicit-mask scope)
    inputs = _inputs(model, [(4, 4)] * 4)
    arguments = dict(batch_size=2, cache_position=torch.arange(4), kv_length=4,
                     attention_mask=torch.ones(2, 4, dtype=torch.long))

    import inspect

    if "q_length" in inspect.signature(masking_utils.ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]).parameters:
        arguments["q_length"] = 4  # transformers 5

    def mask():
        return masking_utils.ALL_MASK_ATTENTION_FUNCTIONS["sdpa"](**arguments)

    assert mask() is None
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(lambda: model(**inputs))
        assert entered.wait(20)
        try:
            during = mask()
        finally:
            release.set()
        future.result()
    assert during is None, "another thread's mask builder saw this thread's training forward"


@check(18)
def _compiled_copies_are_counted():
    """N18 (round 2): a compiled model that is unpickled (or deep-copied) counts its layers again, so Dynamo's cache
    limits and the warm-up before gc.freeze() cover it; and gc.freeze() says in the log that models alive then are
    kept until gc.unfreeze() (kind b: documented, not changed; it prevents 1-2 s collector pauses). On 0327444 an
    unpickled compiled model in a fresh process counted 0 layers and froze the collector on its first call,
    silently."""
    import pickle

    from starVLA.fast import compile as regional

    model = _OneLayer()
    regional._compile_forwards(model.layers, False, regional.RANDOM_OPTIONS)
    before = regional._gc["layers"]
    pickle.loads(pickle.dumps(model))
    copy.deepcopy(model)
    assert regional._gc["layers"] == before + 2, (before, regional._gc["layers"])


@check(19)
def _no_closures_over_the_original():
    """N19 (round 2): the remaining replacements that closed over the object they were installed on act on a copy's
    own state: text_longest's _encode_text encodes with a deep copy's text encoder, frozen_no_grad's guard reads the
    training flag of the module it runs for, grad_cast's step flattens with the optimizer copy's own flatten. On
    0327444 a zeroed deep copy of Wan's interface still encoded with the original (max 2.69), the guard of a training
    copy read the original's eval flag and stayed silent, and an optimizer copy used the original's flatten."""
    from transformers import UMT5Config, UMT5EncoderModel

    from starVLA.fast import deepspeed, frozen, world_model
    from starVLA.model.modules.world_model.Wan2 import _Wan2_Interface

    class Wan(_Wan2_Interface):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.tokenizer = _WordTokenizer()
            self.text_encoder = UMT5EncoderModel(UMT5Config(vocab_size=64, d_model=32, d_kv=8, d_ff=64, num_layers=1,
                                                            num_heads=4, dropout_rate=0.0)).eval()

    wan = Wan()
    assert world_model.text_longest(wan)
    twin = copy.deepcopy(wan)
    with torch.no_grad():
        for p in twin.parameters():
            p.zero_()
    assert twin._encode_text(["pick the cup"], max_length=16).abs().max() == 0

    module = torch.nn.Linear(4, 4).eval()
    frozen._guard("x", module)
    twin = copy.deepcopy(module).train()
    try:
        twin(torch.ones(2, 4))
    except RuntimeError as error:
        assert "frozen_no_grad" in str(error)
    else:
        raise AssertionError("the guard of a training copy stayed silent")

    class DeepSpeedZeroOptimizer:  # the two methods the path touches
        cpu_offload = False

        def __init__(self):
            self.scale = 1

        def flatten(self, tensors):
            return torch.cat(tensors) * self.scale

        def step(self, closure=None):
            return self.flatten([torch.ones(2)]).to(torch.float32)  # same dtype: the flatten itself runs

    optimizer = DeepSpeedZeroOptimizer()
    assert deepspeed.cast_while_flattening(SimpleNamespace(optimizer=optimizer))
    twin = copy.deepcopy(optimizer)
    twin.scale = 3
    assert twin.step().tolist() == [3.0, 3.0] and "flatten" not in vars(twin) and "flatten" not in vars(optimizer)


@check(23)
def _vision_probe_keys_and_dropout():
    """G1 (round 2, found by the pattern sweep): vision_attn's bitwise probe compares calls without dropout and on the
    process's current SDPA kernel settings. With attention dropout in training the exact path must keep upstream's
    per-image calls (same outputs, same random stream), and a decision must be re-probed when the kernel settings
    (deterministic algorithms, enabled SDPA backends) change. On 0327444 neither was part of the decision."""
    from test_fast_paths import _vision_attention_calls

    from starVLA.fast import vision_attn
    from starVLA.model.modules.vlm import monkey_patch

    model = _tiny("qwen3").train()
    for block in model.model.visual.blocks:
        block.attn.attention_dropout = 0.2
    reference = copy.deepcopy(model)
    inputs = _inputs(model, [(4, 4)] * 4)
    from starVLA.fast import _versions
    admitted = _versions.allowed("vision_attn")
    assert vision_attn.apply(SimpleNamespace(model=model)) == admitted
    outputs = []
    for m in (reference, model):
        torch.manual_seed(5)
        outputs.append((m.model.visual(inputs["pixel_values"], grid_thw=inputs["image_grid_thw"]), torch.get_rng_state()))
    def tensor(out):  # transformers 4: a tensor or a tuple; 5: a ModelOutput
        return out if torch.is_tensor(out) else out[0]

    assert torch.equal(tensor(outputs[0][0]), tensor(outputs[1][0]))
    assert torch.equal(outputs[0][1], outputs[1][1])
    for block in model.model.visual.blocks:
        block.attn.attention_dropout = 0.0
    calls = _vision_attention_calls(model.eval(), inputs)
    monkey_patch.decisions.clear()
    with torch.enable_grad():
        monkey_patch._bitwise((4, 16), 4, 8, torch.float32, torch.device("cpu"))
        torch.use_deterministic_algorithms(True)
        try:
            monkey_patch._bitwise((4, 16), 4, 8, torch.float32, torch.device("cpu"))
        finally:
            torch.use_deterministic_algorithms(False)
    assert len(monkey_patch.decisions) == 2, monkey_patch.decisions
    upstream_calls = _vision_attention_calls(reference.eval(), inputs)
    assert (calls < upstream_calls) if admitted else (calls == upstream_calls)


@check(24)
def _every_replacement_keeps_its_signature():
    """N24 (round 2): every replaced method reports the signature of the method it replaces, as #12 made the compile
    wrappers do: condition_once's DiT forward and text_longest's _encode_text included. On 0327444 the DiT's forward
    reported (*args, **kwargs) after condition_once."""
    import inspect

    from starVLA.fast import condition_once, openpi

    dit = _dit()
    before = inspect.signature(dit.forward)
    assert condition_once.apply(_MarkingFramework(dit))
    assert inspect.signature(dit.forward) == before, inspect.signature(dit.forward)
    projection = dit.transformer_blocks[0].attn1.to_k
    assert inspect.signature(projection.forward) == inspect.signature(type(projection).forward.__get__(projection))
    Framework = _prefix_framework()
    framework = Framework()
    before = inspect.signature(framework.embed_prefix)
    assert openpi.one_pass(framework) and openpi.unused_views(framework)
    assert inspect.signature(framework.embed_prefix) == before


# ------------------------------------------------------------- hidden_only: what a framework says it reads (round 3)
@check(4)
def _hidden_only_changes_no_plain_call():
    """#4, #10, #11 and round 3: hidden_only must not change what a call of the model returns unless the caller says it
    reads hidden states only (hidden_only.no_logits). A plain call is the model's own in every context (autocast,
    no_grad / inference mode readers, pickling, copy(), indices, after an optimizer step, after .half() / storage
    swaps of the head) and for any wrapper (post-processing in place or conditionally, a head with dropout); the
    random stream and the model's state see one forward. Before (c3d0016 .. 4bd41cb) the path inferred "no logits
    needed" from output_hidden_states=True and deferred the head: logits came from the reader's context, were lost by
    copy(), indexed as rope_deltas, raised after a head update, were silently wrong after .half()->.float() or a
    storage swap, and in-place / late / random post-processing was misjudged."""
    import io

    from transformers.modeling_outputs import CausalLMOutput

    from starVLA.fast import hidden_only

    torch.manual_seed(0)
    model = _tiny("qwen3").train()
    reference = copy.deepcopy(model)
    inputs = _inputs(model, [(4, 4)] * 4)
    interface = SimpleNamespace(model=model)
    assert hidden_only.apply(interface)
    hidden_only.apply(interface)  # twice: nothing stacks

    def call(m, **extra):
        return m(**inputs, output_hidden_states=True, use_cache=False, **extra)

    for context in ("plain", "autocast", "no_grad", "inference"):
        outs = []
        for m in (reference, model):
            if context == "autocast":
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    out = call(m)
            elif context == "inference":
                with torch.inference_mode():
                    out = call(m)
            else:
                out = call(m)
            if context == "no_grad":
                with torch.no_grad():
                    logits = out.logits
            else:
                logits = out.logits
            outs.append((type(out), logits, out[0], list(out.keys()), out.copy()["logits"]))
        (t0, l0, i0, k0, c0), (t1, l1, i1, k1, c1) = outs
        assert t0 is t1 and k0 == k1 and torch.equal(l0, l1) and torch.equal(i0, i1) and torch.equal(c0, c1), context
        assert l0.requires_grad == l1.requires_grad, context
    out = call(model)
    buffer = io.BytesIO()
    torch.save(out.logits.detach(), buffer)
    with torch.no_grad():  # an optimizer step, then the logits of the earlier forward: as upstream, they are read
        model.lm_head.weight.add_(1.0)
    assert torch.isfinite(out.logits).all()
    assert hidden_only.no_logits(interface) == {"logits_to_keep": 1}
    assert hidden_only.no_logits(SimpleNamespace(model=reference)) == {}  # not applied: nothing changes
    assert "forward" not in vars(model) and "forward" not in vars(model.lm_head)  # nothing is replaced

    # the opt-in: hidden states, gradients and the random stream as upstream; logits of the last position only
    torch.manual_seed(0)
    model, reference = _tiny("qwen3").train(), None
    reference = copy.deepcopy(model)
    interface = SimpleNamespace(model=model)
    assert hidden_only.apply(interface)
    results = []
    for m, extra in ((reference, {}), (model, hidden_only.no_logits(interface))):
        m.zero_grad()
        torch.manual_seed(3)
        out = call(m, **extra)
        out.hidden_states[-1].square().mean().backward()
        results.append((out.hidden_states[-1].detach(), {n: p.grad for n, p in m.named_parameters() if p.grad is not None},
                        torch.get_rng_state(), out.logits.shape[1]))
    (h0, g0, r0, n0), (h1, g1, r1, n1) = results
    assert torch.equal(h0, h1) and g0.keys() == g1.keys() and all(torch.equal(g0[k], g1[k]) for k in g0)
    assert torch.equal(r0, r1) and n0 > 1 and n1 == 1

    class Wrapper(torch.nn.Module):  # the round-3 wrappers: no logits_to_keep, so the path does not apply
        def __init__(self, mode):
            super().__init__()
            self.mode = mode
            self.lm_head = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.5)) \
                if mode == "dropout" else torch.nn.Linear(4, 4)

        def forward(self, x, output_hidden_states=True):
            y = self.lm_head(x)
            if self.mode == "inplace":
                y.tanh_()
            return CausalLMOutput(logits=y, hidden_states=(x + torch.rand_like(x),))

    for mode in ("dropout", "inplace"):
        torch.manual_seed(42)
        a = Wrapper(mode)
        b = copy.deepcopy(a)
        assert not hidden_only.apply(SimpleNamespace(model=b))
        for _ in range(3):
            torch.manual_seed(123)
            r = a(torch.ones(3, 4))
            torch.manual_seed(123)
            o = b(torch.ones(3, 4))
            assert torch.equal(r.logits, o.logits) and torch.equal(r.hidden_states[0], o.hidden_states[0]), mode


# ----------------------------------------------------------- copies, replicas, custom __copy__, pickling (round 3)
class _CustomCopy(torch.nn.Module):  # a class with its own (default-like) shallow copy
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)

    def forward(self, x):
        return torch.nn.functional.dropout(self.linear(x), 0.5, self.training)

    def __copy__(self):
        duplicate = object.__new__(type(self))
        duplicate.__dict__ = self.__dict__.copy()
        return duplicate


@check(25)
def _copies_and_replicas_run_on_themselves():
    """P1 / P3 (round 3): every copy of a module with a fast path runs on itself: a DataParallel replica
    (_replicate_for_data_parallel, its own weights), a shallow copy made by the class's own __copy__ (its own training
    flag), the optimizer of grad_cast shallow-copied, deep-copied and pickled (its own flatten). Checked for a compiled
    layer, condition_once's DiT, OpenPI's embed_prefix and grad_cast. Before, the replacing objects held the original:
    a replica with weight 3 returned the original's 2, a custom __copy__ kept the original's training flag, and
    grad_cast's optimizer failed to unpickle."""
    import pickle

    from starVLA.fast import compile as regional
    from starVLA.fast import condition_once, deepspeed, openpi

    m = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        m.weight.fill_(1)
    regional._compile_forwards(torch.nn.ModuleList([m]), dynamic=True)
    replica = m._replicate_for_data_parallel()  # DataParallel then sets the replica's parameters
    replica.weight = torch.nn.Parameter(torch.full((2, 2), 3.0))
    replica.register_parameter("bias", None)
    with torch.no_grad():
        assert replica(torch.ones(1, 2)).tolist() == [[6.0, 6.0]], "the replica ran the original's weights"
    assert replica(torch.ones(1, 2, requires_grad=True)).tolist() == [[6.0, 6.0]]  # compiled, with gradients

    custom = _CustomCopy()
    regional._compile_forwards(torch.nn.ModuleList([custom]), dynamic=True)
    twin = copy.copy(custom).eval()
    with torch.no_grad():
        assert torch.equal(twin(torch.ones(4, 2)), custom.linear(torch.ones(4, 2))), "the copy ran in training mode"

    dit = _dit()
    assert condition_once.apply(_MarkingFramework(dit))
    replica = dit._replicate_for_data_parallel()  # (the primitive shares the children; replicate() copies them)
    replica.timestep_encoder = copy.deepcopy(dit.timestep_encoder)
    with torch.no_grad():
        for p in replica.timestep_encoder.parameters():
            p.zero_()  # the replica's own module: its output must use it
        x, t = torch.randn(4, 3, 16, dtype=torch.double), torch.arange(4)
        condition = condition_once.repeat_condition(torch.randn(2, 5, 12, dtype=torch.double), 2)
        zeroed = copy.deepcopy(dit)
        for p in zeroed.timestep_encoder.parameters():
            p.zero_()
        expected = type(dit).forward.__wrapped__(zeroed, x, condition.clone(), timestep=t, return_pre_output=True)
        actual = replica(x, condition, timestep=t, return_pre_output=True)
        assert torch.allclose(actual, expected, atol=1e-12), "the replica ran the original's modules"

    framework = _prefix_framework()()
    assert openpi.one_pass(framework) and openpi.unused_views(framework)
    replica = framework._replicate_for_data_parallel()
    replica.vlm = framework.vlm._replicate_for_data_parallel()
    with torch.no_grad():
        replica.vlm.proj.weight.zero_()
        replica.vlm.proj.bias.zero_()
        args = ([torch.ones(2, 3, 4), torch.ones(2, 3, 4)], [torch.ones(2, dtype=torch.bool)] * 2,
                torch.ones(2, 2, dtype=torch.long), torch.ones(2, 2, dtype=torch.bool))
        assert replica.embed_prefix(*args)[0][:, :6].abs().max() == 0, "the replica embedded with the original's VLM"

    class DeepSpeedZeroOptimizer:  # the two methods the path touches
        cpu_offload = False

        def __init__(self):
            self.scale = 1

        def flatten(self, tensors):
            return torch.cat(tensors) * self.scale

        def step(self, closure=None):
            return self.flatten([torch.ones(2)]).to(torch.float32)

    globals()["DeepSpeedZeroOptimizer"] = DeepSpeedZeroOptimizer  # picklable by name
    DeepSpeedZeroOptimizer.__qualname__ = "DeepSpeedZeroOptimizer"
    optimizer = DeepSpeedZeroOptimizer()
    assert deepspeed.cast_while_flattening(SimpleNamespace(optimizer=optimizer))
    for clone in (copy.copy, copy.deepcopy, lambda o: pickle.loads(pickle.dumps(o))):
        twin = clone(optimizer)
        twin.scale = 3
        assert twin.step().tolist() == [3.0, 3.0] and optimizer.step().tolist() == [1.0, 1.0]


@check(26)
def _condition_mark_survives_serialization():
    """P2 (round 3): a tensor made by repeat_condition must stay serializable (torch.save, deepcopy) like any tensor,
    whatever STARVLA_FAST selects, and a loaded copy carries no trusted mark. Before, its stored grad_fn made
    torch.save fail (RepeatBackward0 cannot be pickled)."""
    import io

    from starVLA.fast import condition_once

    marked = condition_once.repeat_condition(torch.ones(2, 3, requires_grad=True), 2)
    buffer = io.BytesIO()
    torch.save(marked, buffer)
    buffer.seek(0)
    loaded = torch.load(buffer, weights_only=False)
    assert torch.equal(loaded, marked) and not condition_once._marked(loaded)
    plain = condition_once.repeat_condition(torch.ones(2, 3), 2)
    duplicate = copy.deepcopy(plain)
    assert torch.equal(duplicate, plain) and not condition_once._marked(duplicate) and condition_once._marked(plain)


# ----------------------------------------------------------------------------------------- OpenPI (round 3)
@check(6)
def _one_pass_subclass_threads_and_fallback():
    """#6 and round 3: openpi_one_pass / unused_views on a subclass whose embed_prefix calls super() (it worked before
    the path; a stand-in `self` broke super()), concurrent calls on one framework (each its own views), deep copies
    (the copy's VLM), and a VLM whose embed_image is set on the instance or a framework whose embed_prefix is: the path
    declines before embedding anything (it embedded the views once together and once more one by one, changing the
    random stream)."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from starVLA.fast import openpi

    Base = _prefix_framework()
    entered, release = threading.Event(), threading.Event()

    class Sub(Base):
        def embed_prefix(self, *args):  # calls super(); the first call waits inside
            if threading.current_thread().name.endswith("_0"):
                entered.set()
                assert release.wait(20)
            return super().embed_prefix(*args)

    def arguments(seed):
        g = torch.Generator().manual_seed(seed)
        return ([torch.randn(2, 3, 4, generator=g), torch.randn(2, 3, 4, generator=g)],
                [torch.ones(2, dtype=torch.bool)] * 2, torch.ones(2, 2, dtype=torch.long), torch.ones(2, 2, dtype=torch.bool))

    torch.manual_seed(0)
    model = Sub()
    expected = [Base.embed_prefix(model, *arguments(seed))[0] for seed in (1, 2)]
    assert openpi.one_pass(model) and openpi.unused_views(model) and openpi.one_pass(model)
    calls = []
    model.vlm.proj.register_forward_hook(lambda module, args, output: calls.append(args[0].shape[0]))
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(model.embed_prefix, *arguments(1))
        assert entered.wait(20)
        try:
            second = pool.submit(model.embed_prefix, *arguments(2)).result()
        finally:
            release.set()
        first = first.result()
    assert torch.allclose(first[0], expected[0], atol=1e-6) and torch.allclose(second[0], expected[1], atol=1e-6)
    assert calls == [4, 4], calls  # one tower call per embed_prefix call, two views each
    twin = copy.deepcopy(model)
    with torch.no_grad():
        for p in twin.parameters():
            p.zero_()
        assert twin.embed_prefix(*arguments(1))[0].abs().max() == 0

    plain = Base()
    embed = plain.vlm.embed_image
    seen = []
    plain.vlm.embed_image = lambda x: (seen.append(x.shape[0]), torch.nn.functional.dropout(embed(x), 0.5))[1]
    assert not openpi.one_pass(plain)  # the VLM's embed_image is an instance attribute: declined
    torch.manual_seed(7)
    plain.embed_prefix(*arguments(1))
    assert seen == [2, 2], seen  # one by one, as without the path: nothing embedded twice
    other = Base()
    other.embed_prefix = Base.embed_prefix.__get__(other)
    assert not openpi.one_pass(other) and not openpi.unused_views(other)


@check(27)
def _openpi_compile_needs_the_engine():
    """P2 (round 3): openpi_compile must not change a training step until the trainer's engine hook has seen a
    DeepSpeed engine: in a training loop of its own with a torch optimizer (no hook, no flag) the layers run eager, so
    unused weights keep a None gradient and AdamW leaves them alone. Before, the compiled layers ran there and AdamW
    decayed the weights the loss does not reach (6.2e-6) and kept state for them."""
    from starVLA import fast
    from starVLA.fast import compile as regional
    from starVLA.fast import openpi

    class Joint(torch.nn.Module):  # the joint layer: two streams, the second does not reach the loss
        def __init__(self):
            super().__init__()
            self.vlm = torch.nn.Module()
            self.vlm.language_model = torch.nn.Module()
            self.vlm.language_model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)])

        def forward_shared_gemma_layer(self, x):
            layers = self.vlm.language_model.layers
            return layers[0](x), layers[1](x)

    saved = os.environ.pop("STARVLA_DISABLE_DEEPSPEED", None)
    try:
        torch.manual_seed(0)
        model = Joint()
        assert openpi.compile_layers(model)
        unused = model.vlm.language_model.layers[1].weight
        before = unused.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
        used, _ = model.forward_shared_gemma_layer(torch.ones(2, 4, requires_grad=True))
        used.sum().backward()
        optimizer.step()
        assert unused.grad is None and torch.equal(unused, before) and unused not in optimizer.state
        assert regional.compiled(model, "forward_shared_gemma_layer").works is None  # never ran compiled
        assert regional.compiled(model, "forward_shared_gemma_layer") is not None  # installed, waiting

        fast.accelerate_engine(_deepspeed_engine(model))
        assert model._starvla_openpi_gate.open
    finally:
        os.environ.pop("STARVLA_DISABLE_DEEPSPEED", None)
        if saved is not None:
            os.environ["STARVLA_DISABLE_DEEPSPEED"] = saved


# ------------------------------------------------------------------------------------------------ compile (round 3)
@check(28)
def _compile_falls_back_from_the_start_of_the_call():
    """P2 (round 3): a compiled layer whose compilation fails after part of it could have run (a graph break before
    random operations; a later specialisation) must give the eager result of one run from the start of the call: the
    whole method is compiled as one graph (fullgraph) before any of it runs, and a compiler error at any later call
    runs that call eagerly; a wrong input raises eager's own error. Before, the first graph ran its dropout, the
    second failed to compile, and the eager rerun drew the masks again (0.909 apart, another random state); after one
    successful call, a compiler error propagated and a wrong input raised a Dynamo error."""
    from starVLA.fast import compile as regional

    @torch.compiler.disable
    def boundary():
        pass

    class Layer(torch.nn.Module):
        def forward(self, x):
            y = torch.nn.functional.dropout(x, p=0.5, training=True)
            boundary()  # a graph break
            return y.sin()

    m, r = Layer(), Layer()
    x = torch.ones(8, 8, requires_grad=True)
    torch.manual_seed(31)
    expected = r(x)
    state = torch.get_rng_state()
    regional._compile_forwards(torch.nn.ModuleList([m]), dynamic=False)
    torch.manual_seed(31)
    assert torch.equal(m(x), expected) and torch.equal(torch.get_rng_state(), state)
    assert regional.compiled(m).works is False  # one graph is not possible here: eager from then on

    a = torch.nn.Linear(4, 3)
    regional._compile_forwards(torch.nn.ModuleList([a]), dynamic=True)
    a(torch.ones(2, 4, requires_grad=True))
    assert regional.compiled(a).works is True
    try:
        a(torch.ones(2, 5, requires_grad=True))
    except RuntimeError as error:
        assert not isinstance(error, torch._dynamo.exc.TorchDynamoException), type(error)
    else:
        raise AssertionError("a wrong input did not raise")
    original = regional._compiled_function

    def broken(*args, **kwargs):
        def compiled(*a, **k):
            raise torch._dynamo.exc.Unsupported("compiler failed on a later specialization")
        return compiled

    regional._compiled_function = broken
    try:
        y = a(torch.ones(3, 4, requires_grad=True))
    finally:
        regional._compiled_function = original
    assert torch.equal(y, torch.nn.functional.linear(torch.ones(3, 4), a.weight, a.bias))


@check(29)
def _gc_freeze_only_when_asked():
    """N18 (round 3): compiled layers must not keep a deleted model alive: gc.freeze() is no longer part of any level
    (it is the by-name path gc_freeze); with the levels, a compiled model that is deleted is collected. Before, the
    freeze after four training calls kept every model alive until gc.unfreeze()."""
    import gc
    import weakref

    from starVLA import fast
    from starVLA.fast import compile as regional

    assert all("gc_freeze" not in names for names in fast.LEVELS.values())
    model = _OneLayer()
    regional._compile_forwards(model.layers, dynamic=True)
    for _ in range(6):
        model(torch.ones(1, 3, requires_grad=True)).sum().backward()
    assert not regional._gc["frozen"]
    alive = weakref.ref(model)
    del model
    gc.collect()
    assert alive() is None, "a deleted compiled model stayed alive"


@check(30)
def _paths_install_once():
    """Round 3: installing the backbone paths twice (hidden_only, then compile_lm, twice) leaves one state per path on
    each method and the same results; nothing is stacked. Before, the head wrapper was wrapped again, its first-call
    observation counted one head call as two and the path declined."""
    from starVLA.fast import compile as regional
    from starVLA.fast import hidden_only

    model = _tiny("qwen3")
    inputs = _inputs(model, [(4, 4)] * 4)
    with torch.no_grad():
        expected = model(**inputs, output_hidden_states=True, use_cache=False).logits
    for _ in range(2):
        interface = SimpleNamespace(model=model)
        assert hidden_only.apply(interface) and regional.apply_lm(interface)
    states = [k for k in vars(model) if k.startswith("_starvla_forward") and not k.endswith(("_class", "__order"))]
    assert len(states) == len(set(states)) and len(states) <= 1, states
    layer = model.model.language_model.layers[0]
    assert sorted(k for k in vars(layer) if k.startswith("_starvla_")) == [
        "_starvla_forward__order", "_starvla_forward_compiled", "_starvla_forward_compiled_class"]
    assert vars(layer)["_starvla_forward__order"] == ("_starvla_forward_compiled",)
    with torch.no_grad():
        assert torch.equal(model(**inputs, output_hidden_states=True, use_cache=False).logits, expected)
    from starVLA.fast import _dispatch

    assert _dispatch.state(layer, "forward", "compiled") is regional.compiled(layer)


@check(31)
def _worker_states_bind_keywords():
    """Round 3 (new design): the worker_prep and worker_examples states take the arguments as upstream's signatures
    bind them, so `build_qwenvl_inputs(images=..., instructions=...)` (the interfaces' own call) and
    `_prepare_examples(examples, include_actions=True)` (PI0's) still get the workers' results; a call upstream would
    reject still raises upstream's error."""
    from starVLA.dataloader import worker_prep

    taken = []
    saved = (worker_prep._take_inputs, worker_prep._take_examples, worker_prep._inputs_arrived,
             worker_prep._examples_arrived, worker_prep._state, worker_prep._settings, worker_prep._settings_state)
    try:
        worker_prep._take_inputs = lambda images, instructions, key, state: taken.append(("inputs", images, instructions))
        worker_prep._take_examples = lambda examples, key, state: taken.append(("examples", examples))
        worker_prep._inputs_arrived = worker_prep._examples_arrived = True
        worker_prep._state = lambda owner, method: None
        worker_prep._settings = lambda owner: None
        worker_prep._settings_state = lambda settings: None
        calls = []
        build = worker_prep._BuildInputs("build_qwenvl_inputs", "key")
        upstream = lambda *args, **kwargs: calls.append((args, kwargs))
        for args, kwargs in ((("i", "t"), {}), (("i",), {"instructions": "t"}), ((), {"images": "i", "instructions": "t"})):
            build(upstream, None, args, kwargs)
        assert taken == [("inputs", "i", "t")] * 3 and len(calls) == 3, taken  # nothing prepared: upstream runs
        taken.clear(), calls.clear()
        build(upstream, None, ("i", "t"), {"solutions": "s"})
        assert not taken and calls == [(("i", "t"), {"solutions": "s"})]
        examples = worker_prep._PrepareExamples("key")
        for args, kwargs in (((["e"], True), {}), ((["e"],), {"include_actions": True}),
                             ((), {"examples": ["e"], "include_actions": True})):
            examples(upstream, None, args, kwargs)
        assert taken == [("examples", ["e"])] * 3, taken
        taken.clear()
        examples(upstream, None, (["e"],), {"include_actions": False})
        examples(upstream, None, (["e"], True, "extra"), {})
        assert not taken
    finally:
        (worker_prep._take_inputs, worker_prep._take_examples, worker_prep._inputs_arrived,
         worker_prep._examples_arrived, worker_prep._state, worker_prep._settings, worker_prep._settings_state) = saved


@check(32)
def _compiled_layers_are_one_graph():
    """Round 3 (new design): compile_lm and compile_vision compile each layer as one graph (fullgraph, so a compiler
    error can only happen before anything ran) on transformers 4.57 and 5.x, and the compiled vision blocks still
    batch the attention chunks. Found while fixing: Dynamo read the thread-local layout of vision_attn from its class
    default (so compiled blocks took the per-chunk path, which cannot be one graph), and transformers 5 reads the
    output collector from a ContextVar in hooks inside each layer (Dynamo cannot trace it): every layer ran eagerly."""
    import copy

    from starVLA import fast
    from starVLA.fast import compile as regional

    for family in ("qwen3", "qwen2_5"):
        torch.manual_seed(0)
        model = _tiny(family).train()
        reference = copy.deepcopy(model)
        inputs = _inputs(model, [(4, 4)] * 4)
        saved = os.environ.get("STARVLA_FAST")
        os.environ["STARVLA_FAST"] = "vision_attn,vision_pos,compile_lm,compile_vision"
        try:
            fast._run("backbone", SimpleNamespace(model=model))
        finally:
            os.environ.pop("STARVLA_FAST", None)
            if saved is not None:
                os.environ["STARVLA_FAST"] = saved
        for _ in range(2):
            ours = model(**inputs, output_hidden_states=True, use_cache=False).hidden_states
            theirs = reference(**inputs, output_hidden_states=True, use_cache=False).hidden_states
            assert len(ours) == len(theirs) and all(torch.allclose(a, b, atol=1e-5) for a, b in zip(ours, theirs))
        from starVLA.fast import _versions
        for layer in (model.model.language_model.layers[0], model.model.visual.blocks[0]):
            state = regional.compiled(layer)
            if layer is model.model.visual.blocks[0] and not _versions.allowed("vision_attn"):
                # Without batching, this compiler may decline the per-image dynamic
                # lengths. Its fullgraph fallback above must still match upstream.
                assert state.works is not None, (family, type(layer).__name__)
            else:
                assert state.works is True, (family, type(layer).__name__)


@check(33)
def _collector_of_a_running_forward():
    """Round 4 F1: on transformers 5, compiling a layer while another thread's forward is recording its hidden states
    (the output collector is replaced then) must not lose them. Before, that forward returned no hidden states."""
    import concurrent.futures
    import threading

    from starVLA.fast import compile as regional

    try:
        from transformers.utils import output_capturing  # noqa: F401
    except ImportError:
        print("transformers 4.x: no output collector, nothing to check")
        return
    model = _tiny("qwen3").eval()
    entered, release = threading.Event(), threading.Event()

    def block(module, args):
        entered.set()
        assert release.wait(60)

    hook = model.model.language_model.layers[0].register_forward_pre_hook(block)

    def run():
        with torch.no_grad():
            return model(input_ids=torch.tensor([[5, 6, 7]]), output_hidden_states=True, use_cache=False)

    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        future = pool.submit(run)
        assert entered.wait(60)
        assert regional._traceable_output_capture()  # what compiling another model's layers does, in this thread
        release.set()
        out = future.result()
    hook.remove()
    assert len(out.hidden_states) == len(model.model.language_model.layers) + 1, len(out.hidden_states)
    again = model(input_ids=torch.tensor([[5, 6, 7]]), output_hidden_states=True, use_cache=False)
    assert all(torch.equal(a, b) for a, b in zip(again.hidden_states, out.hidden_states))


_LOADED_DIT = r"""
import sys, torch
sys.path[:0] = [sys.argv[2], sys.argv[2] + "/tests"]
from starVLA.fast import condition_once, compile as regional
from test_fast_regressions import _dit
model = torch.load(sys.argv[1], weights_only=False)
reference = _dit(); reference.load_state_dict(model.state_dict())
torch.manual_seed(42)
x = torch.randn(4, 3, 16, dtype=torch.double)
for change in (False, True):
    c = condition_once.repeat_condition(torch.randn(2, 5, 12, dtype=torch.double, requires_grad=True), 2)
    if change:
        c[2:].add_(3)  # changed in place after marking: no longer two copies
    t = torch.arange(4)
    a = reference(x, c.detach().clone().requires_grad_(), timestep=t, return_pre_output=True)
    b = model(x, c, timestep=t, return_pre_output=True)
    assert torch.allclose(a, b, atol=1e-8, rtol=1e-8), (change, (a - b).abs().max().item())
assert regional.compiled(model.transformer_blocks[0]).works is True
print("ok")
"""


@check(34)
def _loaded_model_restores_every_path():
    """Round 4 F2: a model saved with condition_once and compile_head and loaded in a fresh process must check its
    conditioning marks there too (a marked tensor changed in place is projected as upstream). Before, only the compiled
    blocks restored their dispatcher, the compiled processors trusted a stale mark and the output differed by 2.3."""
    import tempfile

    from starVLA.fast import compile as regional
    from starVLA.fast import condition_once

    torch.manual_seed(0)
    dit = _dit()
    assert condition_once.apply(_MarkingFramework(dit)) and regional.apply_head(_MarkingFramework(dit))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "dit.pt")
        torch.save(dit, path)
        result = subprocess.run([sys.executable, "-c", _LOADED_DIT, path, root], capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().endswith("ok"), result.stdout[-3000:] + result.stderr[-3000:]


@check(35)
def _hidden_only_needs_a_plain_head():
    """Round 4 F3: hidden_only must not apply to a head with dropout (an lm_head LoRA with lora_dropout): on one
    position it draws other random numbers, so the action loss and gradients change. Nor when the head gets hooks or is
    replaced after the path was applied (checked at every call)."""
    import copy

    from starVLA.fast import hidden_only

    model = _tiny("qwen3").train()
    model.lm_head = torch.nn.Sequential(torch.nn.Dropout(0.5), model.lm_head)
    assert not hidden_only.apply(SimpleNamespace(model=model))
    plain = _tiny("qwen3").train()
    interface = SimpleNamespace(model=plain)
    assert hidden_only.apply(interface) and hidden_only.no_logits(interface) == {"logits_to_keep": 1}
    hook = plain.lm_head.register_forward_hook(lambda *args: None)
    assert hidden_only.no_logits(interface) == {}
    hook.remove()
    plain.lm_head = torch.nn.Sequential(torch.nn.Dropout(0.5), plain.lm_head)
    assert hidden_only.no_logits(interface) == {}
    reference = copy.deepcopy(plain)
    results = []
    for m, extra in ((reference, {}), (plain, hidden_only.no_logits(interface))):
        torch.manual_seed(123)
        out = m(input_ids=torch.tensor([[5, 6, 7, 8]]), output_hidden_states=True, use_cache=False, **extra)
        loss = (out.hidden_states[-1] - torch.randn_like(out.hidden_states[-1])).square().mean()
        loss.backward()
        results.append((loss.item(), m.model.language_model.embed_tokens.weight.grad))
    assert results[0][0] == results[1][0] and torch.equal(results[0][1], results[1][1])


@check(36)
def _condition_once_only_over_diffusers_processor():
    """Round 4 F4: condition_once must not apply to a cross-attention whose processor is a subclass of diffusers'
    AttnProcessor2_0 (it may compute something else, which the projected path would skip). Before, a subclass that
    scaled its output was bypassed (output differed by 0.66)."""
    import copy

    from diffusers.models.attention_processor import AttnProcessor2_0

    from starVLA.fast import condition_once

    class Scaled(AttnProcessor2_0):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs) * 2

    torch.manual_seed(1)
    dit = _dit()
    dit.transformer_blocks[0].attn1.set_processor(Scaled())
    reference = copy.deepcopy(dit)
    assert not condition_once.apply(_MarkingFramework(dit))
    x, t = torch.randn(4, 3, 16, dtype=torch.double), torch.arange(4)
    c = condition_once.repeat_condition(torch.randn(2, 5, 12, dtype=torch.double), 2)
    assert torch.equal(reference(x, c, timestep=t, return_pre_output=True), dit(x, c, timestep=t, return_pre_output=True))


@check(37)
def _marked_tensor_loads_with_weights_only():
    """Round 4 F5: a tensor made by repeat_condition must save and load with torch.load's default (weights_only);
    the loaded copy carries no trusted mark. Before, the mark's graph-node holder pickled as a custom global that the
    default loader refuses (UnpicklingError), whatever STARVLA_FAST selected."""
    import io

    from starVLA.fast import condition_once

    for states in (torch.ones(2, 3), torch.ones(2, 3, requires_grad=True)):
        marked = condition_once.repeat_condition(states, 2)
        assert condition_once._marked(marked)
        buffer = io.BytesIO()
        torch.save(marked.detach() if marked.requires_grad else marked, buffer)
        buffer.seek(0)
        loaded = torch.load(buffer)
        assert torch.equal(loaded, marked) and not condition_once._marked(loaded)
    marked = condition_once.repeat_condition(torch.ones(2, 3), 2)
    buffer = io.BytesIO()
    torch.save({"conditioning": marked}, buffer)
    buffer.seek(0)
    assert not condition_once._marked(torch.load(buffer)["conditioning"])


@check(38)
def _copied_model_waits_for_its_own_engine():
    """Round 4 F6: a deep copy (or pickle) of a model whose openpi_compile gate a DeepSpeed engine opened must run eager
    until its own trainer's engine hook sees a DeepSpeed engine: trained with a plain torch optimizer, an unused
    weight keeps grad None and is not decayed. Before, the copy shared the open gate."""
    import copy
    import pickle

    from starVLA.fast import compile as regional
    from starVLA.fast import openpi

    model = _JointFramework()
    assert openpi.compile_layers(model)
    openpi.require_deepspeed(_deepspeed_engine(model))
    assert model._starvla_openpi_gate.open
    for twin in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        gate = twin._starvla_openpi_gate
        assert not gate.open and model._starvla_openpi_gate.open
        states = [regional.compiled(twin, "forward_shared_gemma_layer")]
        states += [regional.compiled(layer) for layer in twin.vlm.vision_tower.vision_model.encoder.layers]
        assert all(state.gate is gate for state in states)
        openpi.require_deepspeed(_deepspeed_engine(twin))
        assert gate.open


@check(39)
def _condition_once_with_projection_hooks():
    """Round 5 F1: a forward pre-hook on a key / value projection (a per-row adapter) may treat the copies differently:
    such conditioning is projected as upstream. Before, the hook ran on the first copy only and its output was
    repeated (output 1.69 apart). DeepSpeed's own parameter hooks do not count."""
    import copy

    from starVLA.fast import condition_once

    def per_row(module, args):
        x = args[0]
        return (x + torch.arange(x.shape[0], dtype=x.dtype)[:, None, None],)

    torch.manual_seed(42)
    dit = _dit()
    for block in dit.transformer_blocks:
        block.attn1.to_k.register_forward_pre_hook(per_row)
        block.attn1.to_v.register_forward_pre_hook(per_row)
    reference = copy.deepcopy(dit)
    assert condition_once.apply(_MarkingFramework(dit))
    x, t = torch.randn(4, 3, 16, dtype=torch.double), torch.arange(4)
    c = condition_once.repeat_condition(torch.randn(2, 5, 12, dtype=torch.double, requires_grad=True), 2)
    assert torch.allclose(reference(x, c, timestep=t, return_pre_output=True),
                          dit(x, c, timestep=t, return_pre_output=True), atol=1e-12, rtol=1e-12)
    from starVLA.fast import hidden_only

    def deepspeed_hook(module, args):
        return None

    deepspeed_hook.__module__ = "deepspeed.runtime.zero.parameter_offload"
    plain = torch.nn.Linear(2, 2)
    plain.register_forward_pre_hook(deepspeed_hook)
    assert hidden_only.plain_linear(plain)


@check(40)
def _hidden_only_sees_an_instance_forward():
    """Round 5 F2: a Linear head whose instance has its own forward (dropout before the projection) is not plain:
    hidden_only must pass nothing. Before, only the class's forward was checked and the loss and gradients changed."""
    import types

    from starVLA.fast import hidden_only

    model = _tiny("qwen3")
    interface = SimpleNamespace(model=model)
    assert hidden_only.apply(interface)

    def stochastic(self, x):
        return torch.nn.functional.linear(torch.nn.functional.dropout(x, p=0.5, training=True), self.weight, self.bias)

    model.lm_head.forward = types.MethodType(stochastic, model.lm_head)
    assert hidden_only.no_logits(interface) == {}
    fresh = _tiny("qwen3")
    fresh.lm_head.forward = types.MethodType(stochastic, fresh.lm_head)
    assert not hidden_only.apply(SimpleNamespace(model=fresh))


@check(41)
def _openpi_gate_admits_the_engine_model_only():
    """Round 5 F3 + F4: openpi_compile's layers run compiled only for the model a DeepSpeed engine with a ZeRO
    optimizer steps. A shallow copy of it (another object) trained with torch's AdamW stays eager (its unused weight
    keeps grad None, no decay); a DeepSpeed engine that steps the client's AdamW (no ZeRO) removes the compiled layers.
    Before, the shallow copy shared the open gate, and any DeepSpeed engine opened it (unused weights decayed)."""
    import copy

    from starVLA.fast import compile as regional
    from starVLA.fast import openpi

    class Joint(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vlm = torch.nn.Module()
            self.vlm.language_model = torch.nn.Module()
            self.vlm.language_model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)])

        def forward_shared_gemma_layer(self, x):
            a, b = self.vlm.language_model.layers
            return a(x), b(x)

    def step(model):
        unused = model.vlm.language_model.layers[1].weight
        before = unused.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
        used, _ = model.forward_shared_gemma_layer(torch.ones(2, 4, requires_grad=True))
        used.sum().backward()
        optimizer.step()
        return unused.grad is None and torch.equal(unused, before) and unused not in optimizer.state

    torch.manual_seed(0)
    model = Joint()
    assert openpi.compile_layers(model)
    openpi.require_deepspeed(_deepspeed_engine(model))
    twin = copy.copy(model)
    assert twin._starvla_openpi_gate is model._starvla_openpi_gate and model._starvla_openpi_gate.open
    assert step(twin), "a shallow copy ran compiled under torch's AdamW"
    assert regional.compiled(twin, "forward_shared_gemma_layer").works is None
    other = Joint()
    assert openpi.compile_layers(other)
    openpi.require_deepspeed(_deepspeed_engine(other, zero=False))
    assert regional.compiled(other, "forward_shared_gemma_layer") is None and step(other)


@check(42)
def _dispatch_order_is_per_instance():
    """Round 5 F5: the states of one instance wrap each other in the order they were installed on that instance,
    whatever another instance of the class installed first. Before, the order was the class's first installation in
    the process: a model selecting openpi_one_pass,unused_views after another that selected unused_views alone
    embedded the unused view (6 images instead of 4)."""
    from starVLA import fast
    from starVLA.fast import _dispatch

    class M:
        def f(self, x):
            return x

    m, n = M(), M()
    add = lambda call, owner, args, kwargs: call(*args, **kwargs) + 1
    mul = lambda call, owner, args, kwargs: call(*args, **kwargs) * 2
    _dispatch.install(m, "f", "a", add), _dispatch.install(m, "f", "b", mul)
    _dispatch.install(n, "f", "b", mul), _dispatch.install(n, "f", "a", add)
    assert (m.f(0), n.f(0)) == (2, 1)
    Framework = _prefix_framework()
    saved = os.environ.get("STARVLA_FAST")
    try:
        os.environ["STARVLA_FAST"] = "unused_views"
        fast.accelerate_framework(Framework())
        os.environ["STARVLA_FAST"] = "openpi_one_pass,unused_views"
        model = Framework()
        fast.accelerate_framework(model)
    finally:
        os.environ.pop("STARVLA_FAST", None)
        if saved is not None:
            os.environ["STARVLA_FAST"] = saved
    seen = []
    model.vlm.proj.register_forward_pre_hook(lambda module, args: seen.append(args[0].shape[0]))
    images = [torch.ones(2, 3, 4), torch.ones(2, 3, 4), torch.zeros(2, 3, 4)]
    masks = [torch.ones(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool)]
    model.embed_prefix(images, masks, torch.ones(2, 2, dtype=torch.long), torch.ones(2, 2, dtype=torch.bool))
    assert seen == [4], seen


@check(43)
def _capabilities_not_versions():
    """Unknown version metadata admits the same paths; a changed internal declines once."""
    import contextlib
    import io
    from unittest.mock import patch
    from starVLA import fast
    from starVLA.fast import _versions

    saved_installed = dict(_versions._installed)
    saved_warned = set(_versions._warned)
    try:
        assert set(_versions.REQUIRES) == set(_versions.CHECKS) == set(fast.FAST_PATHS)
        baseline = {n for n in fast.FAST_PATHS if _versions.allowed(n)}
        for library in _versions.TESTED_ON:
            _versions._installed[library] = "999.0.0+unknown"
        assert {n for n in fast.FAST_PATHS if _versions.allowed(n)} == baseline
        assert "hidden_only" in baseline
        with patch.dict(os.environ, STARVLA_FAST="hidden_only"):
            fast._cache = (None, frozenset())
            model = _tiny("qwen3").train()
            applied, _ = fast._run("backbone", SimpleNamespace(model=model))
            assert applied == ["hidden_only"]  # the unknown release actually installs the fast path
        _versions._warned.clear()
        log = io.StringIO()
        with patch.object(torch.nn.Linear, "forward", lambda changed: None):
            with contextlib.redirect_stdout(log):
                assert not _versions.allowed("hidden_only")
                assert not _versions.allowed("hidden_only")
            assert log.getvalue().count("path declined") == 1
            with patch.dict(os.environ, STARVLA_FAST="hidden_only"):
                fast._cache = (None, frozenset())
                assert not fast.selection()
                model = _tiny("qwen3").train()
                reference = copy.deepcopy(model)
                inputs = _inputs(model, [(4, 4)] * 4)
                assert fast._run("backbone", SimpleNamespace(model=model)) == ([], [])
                # Restore the internal before upstream executes it.
        torch.manual_seed(1)
        a = model(**inputs, output_hidden_states=True, use_cache=False)
        torch.manual_seed(1)
        b = reference(**inputs, output_hidden_states=True, use_cache=False)
        assert torch.equal(a.logits, b.logits)
        assert all(torch.equal(x, y) for x, y in zip(a.hidden_states, b.hidden_states))
        with patch.object(torch.nn.Linear, "forward", lambda self, input, new_required: None):
            assert not _versions.allowed("hidden_only")
        with patch.object(torch._C._autograd, "_top_saved_tensors_default_hooks", None, create=True):
            assert not _versions.allowed("vision_attn")
            assert not _versions.allowed("vision_attn_relaxed")
            assert _versions.allowed("vision_pos")
        _versions._installed["diffusers"] = None
        assert not _versions.allowed("condition_once")
    finally:
        _versions._installed.clear()
        _versions._installed.update(saved_installed)
        _versions._warned.clear()
        _versions._warned.update(saved_warned)
        fast._cache = (None, frozenset())


@check(44)
def _unknown_output_collector_declines():
    """Capability policy: the compile paths rely on transformers 5's output collector (a CompileableContextVar, replaced
    by a per-thread equivalent). A transformers whose collector is anything else (simulated here) makes them decline
    with one warning; the layers run as upstream."""
    import contextlib
    import io
    import types

    import transformers.utils

    from starVLA.fast import compile as regional

    class Unknown:  # another implementation of the collector
        def get(self):
            return None

        def set(self, value):
            return None

        def reset(self, token):
            return None

    # Import/build upstream before replacing the module: TF5 lazily imports other
    # output_capturing helpers during model construction, outside this patch.
    model = _tiny("qwen3").train()
    fake = types.ModuleType("transformers.utils.output_capturing")
    fake._active_collector = Unknown()
    saved_module = sys.modules.get("transformers.utils.output_capturing")
    saved_attribute = getattr(transformers.utils, "output_capturing", None)
    sys.modules["transformers.utils.output_capturing"] = fake
    transformers.utils.output_capturing = fake
    try:
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            assert not regional.apply_lm(SimpleNamespace(model=model))
            assert not regional.apply_head(_MarkingFramework(_dit()))
        assert regional.compiled(model.model.language_model.layers[0]) is None
        assert log.getvalue().count("not the one these paths were verified with") == 1, log.getvalue()
        assert isinstance(fake._active_collector, Unknown)  # left alone
        del fake._active_collector
        assert not regional.apply_lm(SimpleNamespace(model=model))
        assert regional.compiled(model.model.language_model.layers[0]) is None
    finally:
        if saved_module is None:
            sys.modules.pop("transformers.utils.output_capturing", None)
        else:
            sys.modules["transformers.utils.output_capturing"] = saved_module
        if saved_attribute is None:
            delattr(transformers.utils, "output_capturing")
        else:
            transformers.utils.output_capturing = saved_attribute


# ---------------------------------------------------------------------------------------------------------------------
def _run_in_subprocess(number):
    result = subprocess.run([sys.executable, os.path.abspath(__file__), str(number)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


for _number, _check in list(CHECKS.items()):  # one pytest test per check, each in its own process
    globals()[f"test_{_number}_{_check.__name__.lstrip('_')}"] = (lambda number: lambda: _run_in_subprocess(number))(_number)


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    selected = sys.argv[1:] or sorted(CHECKS, key=lambda k: (int(k.rstrip('abcdefgh')), k))
    if len(sys.argv) > 1:
        for number in selected:
            CHECKS[number]()
            print(f"ok #{number}: {CHECKS[number].__doc__.split(':')[0].split()[0]}", flush=True)
    else:
        for number in selected:
            _run_in_subprocess(number)
            print(f"ok #{number}", flush=True)
