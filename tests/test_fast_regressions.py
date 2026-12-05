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

    def framework():
        model = torch.nn.Module()
        model.vlm = torch.nn.Module()
        model.vlm.language_model = torch.nn.Module()
        model.vlm.language_model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
        model.vlm.vision_tower = torch.nn.Module()
        model.vlm.vision_tower.vision_model = torch.nn.Module()
        model.vlm.vision_tower.vision_model.encoder = torch.nn.Module()
        model.vlm.vision_tower.vision_model.encoder.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
        model.forward_shared_gemma_layer = types_method(model)
        return model

    def types_method(model):
        import types

        class Joint:  # a class method, as on PI0
            def forward_shared_gemma_layer(self, x):
                return x

        return types.MethodType(Joint.forward_shared_gemma_layer, model)

    def compiled(model):
        layer = model.vlm.vision_tower.vision_model.encoder.layers[0]
        return [isinstance(vars(o).get(n), regional._CompiledForTraining)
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

    from starVLA.fast import vision_attn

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
        assert vision_attn.apply(SimpleNamespace(model=model))
        if order == "after":
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        assert same(step(model, inputs), expected), order

    model = _tiny("qwen3").train()  # a torch checkpoint around each vision block, outside transformers' flag
    inputs = _inputs(model, [(4, 4)] * 4)
    expected = step(copy.deepcopy(model), inputs)
    assert vision_attn.apply(SimpleNamespace(model=model))
    batched = _vision_attention_calls(model, inputs)
    for block in model.model.visual.blocks:
        block.forward = functools.partial(torch.utils.checkpoint.checkpoint, type(block).forward.__get__(block),
                                          use_reentrant=False)
    assert same(step(model, inputs), expected), "manual checkpoint"
    for block in model.model.visual.blocks:
        del block.forward
    assert batched < _vision_attention_calls(_tiny("qwen3"), inputs)  # without checkpointing it batches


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
    hook = patched.transformer_blocks[0].attn1.to_k.register_forward_hook(lambda m, a, o: projected.append(o.shape))
    base = torch.randn(2, 5, 12, dtype=torch.double)
    results = []
    for model in (reference, patched):
        leaf = base.clone().requires_grad_()
        results.append(run(model, repeat_condition(leaf, 2), leaf))
    hook.remove()
    assert all(torch.allclose(a, b, atol=1e-12, rtol=1e-10) for a, b in zip(results[0][:2], results[1][:2]))
    assert projected and projected[0][0] == 4  # the projection's output still has every row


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


@check("11b")
def _hidden_only_first_call_has_no_side_effects():
    """#11, round 2: deciding whether hidden_only applies must not run anything twice or touch global state: a
    caller's DynamicCache gets one forward's keys and values, a BatchNorm one update, and another thread's random
    draws are not rewound; a wrapper that starts post-processing its logits after the first call fails with an
    error that names hidden_only. On 0327444 the failed trial and its rerun wrote the cache twice (length 3 -> 6),
    updated BatchNorm twice, and restoring the global random state replayed another thread's draws."""
    import threading

    from transformers import DynamicCache, Gemma2Config, Gemma2ForCausalLM

    from starVLA.fast import hidden_only

    config = Gemma2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=2, head_dim=8, max_position_embeddings=32,
                          attention_dropout=0.0)
    torch.manual_seed(0)
    model = Gemma2ForCausalLM._from_config(config, attn_implementation="eager").eval()
    reference = copy.deepcopy(model)
    assert hidden_only.apply(SimpleNamespace(model=model))
    results = []
    for m in (reference, model, model):
        cache = DynamicCache()
        with torch.no_grad():
            out = m(input_ids=torch.tensor([[2, 4, 6]]), past_key_values=cache, use_cache=True,
                    output_hidden_states=True)
        results.append((cache.get_seq_length(), out.logits))
    assert all(length == 3 for length, _ in results), [length for length, _ in results]
    assert all(torch.equal(logits, results[0][1]) for _, logits in results)

    class Stateful(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bn, self.lm_head = torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 3)

        def forward(self, x, output_hidden_states=False):
            h = self.bn(x)
            return {"logits": torch.tanh(self.lm_head(h)), "hidden_states": (h,)}

    m = Stateful()
    r = copy.deepcopy(m)
    assert hidden_only.apply(SimpleNamespace(model=m))
    x = torch.randn(3, 4)
    for _ in range(2):
        r(x, output_hidden_states=True), m(x, output_hidden_states=True)
    assert r.bn.num_batches_tracked == m.bn.num_batches_tracked == 2 and torch.equal(r.bn.running_mean, m.bn.running_mean)

    class Postprocessed(torch.nn.Module):  # its first call waits while another thread draws random numbers
        def __init__(self, entered, release):
            super().__init__()
            self.lm_head, self.entered, self.release, self.calls = torch.nn.Linear(4, 3), entered, release, 0

        def forward(self, x, output_hidden_states=False):
            self.calls += 1
            if self.calls == 1:
                self.entered.set()
                assert self.release.wait(10)
            return {"logits": torch.tanh(self.lm_head(x)), "hidden_states": (x,)}

    entered, release = threading.Event(), threading.Event()
    m = Postprocessed(entered, release)
    assert hidden_only.apply(SimpleNamespace(model=m))
    torch.manual_seed(491)
    worker = threading.Thread(target=lambda: m(torch.ones(2, 4), output_hidden_states=True))
    worker.start()
    assert entered.wait(10)
    other = torch.rand(8)
    release.set()
    worker.join(10)
    assert not torch.equal(other, torch.rand(8)), "another thread's random draws were replayed"

    config.final_logit_softcapping = None
    m = Gemma2ForCausalLM._from_config(config, attn_implementation="eager").eval()
    assert hidden_only.apply(SimpleNamespace(model=m))
    ids = torch.tensor([[2, 4, 6]])
    m(input_ids=ids, output_hidden_states=True, use_cache=False)
    assert isinstance(m(input_ids=ids, output_hidden_states=True, use_cache=False), hidden_only.HiddenOnlyOutput)
    m.config.final_logit_softcapping = 30.0
    try:
        m(input_ids=ids, output_hidden_states=True, use_cache=False)
    except RuntimeError as error:
        assert "hidden_only" in str(error)
    else:
        raise AssertionError("expected an error that names hidden_only")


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


@check("4b")
def _hidden_only_output_lifecycle():
    """#4, round 2: a deferred-logits output that is pickled (or deep-copied) must keep the logits of its forward
    (they are computed when it is pickled; version counters do not survive pickling), and a read after the head's
    weight was replaced by another Parameter or converted (`.half()`) must raise an error that names hidden_only
    instead of computing with other weights. On 0327444 a pickled output raised a weight-version error although no
    weight had changed, a replaced Parameter gave logits of the new weights (difference 0.62), and .half() failed
    with a dtype mismatch."""
    import io

    from starVLA.fast import hidden_only

    def build():
        torch.manual_seed(0)
        model = _tiny("qwen3").train()
        inputs = _inputs(model, [(4, 4)] * 4)
        expected = model(**inputs, output_hidden_states=True, use_cache=False).logits.detach()
        assert hidden_only.apply(SimpleNamespace(model=model))
        model(**inputs, output_hidden_states=True, use_cache=False)  # the first call decides
        out = model(**inputs, output_hidden_states=True, use_cache=False)
        assert isinstance(out, hidden_only.HiddenOnlyOutput)
        return model, out, expected

    model, out, expected = build()
    buffer = io.BytesIO()
    torch.save(out, buffer)
    buffer.seek(0)
    assert torch.equal(torch.load(buffer, weights_only=False).logits.detach(), expected)

    for change in ("replace", "half"):
        model, out, _ = build()
        if change == "replace":
            model.lm_head.weight = torch.nn.Parameter(torch.zeros_like(model.lm_head.weight))
        else:
            model.half()
        try:
            out.logits
        except RuntimeError as error:
            assert "hidden_only" in str(error), (change, str(error)[:200])
        else:
            raise AssertionError(f"{change}: logits of other weights returned for an earlier forward")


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

    hook = a.transformer_blocks[0].attn1.to_k.register_forward_pre_hook(pause)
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


@check(6)
def _openpi_copy_uses_its_own_vlm():
    """#6: openpi_one_pass and unused_views (alone and together) must leave a deep copy of the framework computing with
    the copy's VLM, and must not install twice. On c3d0016 the replaced embed_prefix closed over the original's bound
    method and VLM: a copy with all weights zeroed still returned the original's embeddings."""
    from starVLA.fast import openpi

    Framework = _prefix_framework()
    torch.manual_seed(0)
    args = ([torch.randn(2, 3, 4), torch.randn(2, 3, 4)], [torch.ones(2, dtype=torch.bool)] * 2,
            torch.ones(2, 2, dtype=torch.long), torch.ones(2, 2, dtype=torch.bool))
    for paths in (["one_pass"], ["unused_views"], ["one_pass", "unused_views"]):
        model = Framework()
        reference = model.embed_prefix(*args)[0]
        for path in paths + paths:  # twice: installed once
            assert getattr(openpi, path)(model)
        assert torch.allclose(model.embed_prefix(*args)[0], reference, atol=1e-6)  # the same embeddings to rounding
        twin = copy.deepcopy(model)
        with torch.no_grad():
            for p in twin.parameters():
                p.zero_()
            assert twin.embed_prefix(*args)[0].abs().max() == 0, f"{paths}: the copy used the original's weights"
        assert model.embed_prefix(*args)[0].abs().max() > 0
        assert "embed_image" not in vars(model.vlm) and "embed_image" not in vars(twin.vlm)
        chain, function = [], vars(model)["embed_prefix"]
        while function is not None:
            chain.append(type(function).__name__)
            function = function.replaced
        assert len(chain) == len(paths), chain


@check("6b")
def _one_pass_concurrent_calls():
    """#6, round 2: two concurrent embed_prefix calls on the same framework with openpi_one_pass must each get their
    own views' embeddings, also when an earlier replacement of embed_prefix is in the chain; nothing is set on the
    framework or its VLM during a call. On 0327444 the second call found the first call's temporary embed_image
    (a lookup by tensor id) and raised KeyError."""
    import threading
    import types
    from concurrent.futures import ThreadPoolExecutor

    from starVLA.fast import openpi

    Framework = _prefix_framework()
    torch.manual_seed(0)
    model = Framework()
    original = Framework.embed_prefix
    entered, release = threading.Event(), threading.Event()

    def gated(self, *args):  # an earlier replacement; the first call waits inside it
        if threading.current_thread().name.endswith("_0"):
            entered.set()
            assert release.wait(20)
        return original(self, *args)

    def arguments(seed):
        g = torch.Generator().manual_seed(seed)
        return ([torch.randn(2, 3, 4, generator=g), torch.randn(2, 3, 4, generator=g)],
                [torch.ones(2, dtype=torch.bool)] * 2, torch.ones(2, 2, dtype=torch.long), torch.ones(2, 2, dtype=torch.bool))

    expected = [original(model, *arguments(seed))[0] for seed in (1, 2)]
    model.embed_prefix = types.MethodType(gated, model)
    assert openpi.one_pass(model)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(model.embed_prefix, *arguments(1))
        assert entered.wait(20)
        try:
            second = pool.submit(model.embed_prefix, *arguments(2)).result()
        finally:
            release.set()
        first = first.result()
    assert torch.allclose(first[0], expected[0], atol=1e-6) and torch.allclose(second[0], expected[1], atol=1e-6)
    assert "embed_image" not in vars(model.vlm)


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
    from starVLA.model.modules.vlm import monkey_patch

    a, b = _tiny("qwen3"), _tiny("qwen3")
    b.config.text_config.use_cache = False
    inputs = _inputs(b, [(4, 4)] * 4)
    reference = _vision_attention_calls(b, inputs)
    saved = os.environ.get("STARVLA_FAST")
    try:
        os.environ["STARVLA_FAST"] = "vision_attn_relaxed,vision_pos"
        assert set(fast._run("backbone", SimpleNamespace(model=a))[0]) == {"vision_attn_relaxed", "vision_pos"}
        os.environ["STARVLA_FAST"] = "off"
        fast._run("backbone", SimpleNamespace(model=b))
        assert _vision_attention_calls(b, inputs) == reference, "the off model's vision attention was batched"
        assert "rot_pos_emb" not in b.model.visual.__dict__.get("_starvla_tables", {}), "the off model memoized"
        assert _vision_attention_calls(a, _inputs(a, [(4, 4)] * 4)) < reference  # the relaxed model batches
        c = _tiny("qwen2_5")
        os.environ["STARVLA_FAST"] = "vision_attn"
        assert fast._run("backbone", SimpleNamespace(model=c))[0] == ["vision_attn"]
        monkey_patch.decisions.clear()
        _vision_attention_calls(c, _inputs(c, [(4, 4)] * 4))
        assert monkey_patch.decisions, "the exact path ran no probe"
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
    from starVLA.fast import openpi

    def framework():
        model = torch.nn.Module()
        model.vlm = torch.nn.Module()
        model.vlm.language_model = torch.nn.Module()
        model.vlm.language_model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
        model.forward_shared_gemma_layer = lambda *args: args
        return model

    saved = os.environ.get("STARVLA_DISABLE_DEEPSPEED")
    try:
        os.environ["STARVLA_DISABLE_DEEPSPEED"] = "1"
        plain = framework()
        assert not openpi.compile_layers(plain), "openpi_compile applied without DeepSpeed"
        assert not getattr(plain, "_starvla_openpi_compiled", False) and "forward_shared_gemma_layer" in vars(plain)
        assert not hasattr(vars(plain)["forward_shared_gemma_layer"], "compiled")
        del os.environ["STARVLA_DISABLE_DEEPSPEED"]
        assert openpi.compile_layers(framework())  # the trainer's default: DeepSpeed
    finally:
        os.environ.pop("STARVLA_DISABLE_DEEPSPEED", None)
        if saved is not None:
            os.environ["STARVLA_DISABLE_DEEPSPEED"] = saved


# ------------------------------------------------------------------------------------------------------------------ #10
@check(10)
def _hidden_only_output_indexes_like_model_output():
    """#10: the output of a hidden-only call must index, slice, iterate and convert to a tuple like the ModelOutput
    it stands for: outputs[0] is the logits of a call without labels. On c3d0016 integer indices went to the wrapper's
    output without logits, and outputs[0] returned Qwen3-VL's rope_deltas ([2, 1]) instead of the logits."""
    from starVLA.fast import hidden_only

    model = _tiny("qwen3")
    inputs = _inputs(model, [(4, 4)] * 4)
    reference = model(**inputs, output_hidden_states=True, use_cache=False)
    assert hidden_only.apply(SimpleNamespace(model=model))
    model(**inputs, output_hidden_states=True, use_cache=False)  # the first call decides (default forward)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    assert isinstance(out, hidden_only.HiddenOnlyOutput)

    def same(a, b):
        if isinstance(a, (tuple, list)):
            return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if callable(getattr(a, "keys", None)):  # a nested ModelOutput (transformers 5: image_outputs)
            return type(a) is type(b) and list(a.keys()) == list(b.keys()) and all(same(a[k], b[k]) for k in a.keys())
        return torch.equal(a, b) if torch.is_tensor(a) else a == b

    assert list(out.keys()) == list(reference.keys()) and list(out) == list(reference) and len(out) == len(reference)
    assert same(out[0], reference[0]) and out[0].shape == reference.logits.shape, getattr(out[0], "shape", None)
    assert same(out[-1], reference[-1]) and same(out[1:], reference[1:]) and same(out[:2], reference[:2])
    assert same(out.to_tuple(), reference.to_tuple()) and same(out.values(), list(reference.values()))
    assert same(out.get("logits"), reference.get("logits")) and out.get("loss") is None


@check("3b")
def _shallow_copy_runs_the_copy():
    """#3, round 2: a shallow copy (copy.copy) of a module whose method a fast path replaced must run the copy: its
    training flag, its own replacing object. Checked for a compiled layer, hidden_only's model, condition_once's DiT
    and OpenPI's embed_prefix. On 0327444 copy.copy(dropout).eval() of a compiled dropout layer still ran the
    original (training) forward: all 64 outputs differed from eval mode."""
    from starVLA.fast import compile as regional
    from starVLA.fast import condition_once, hidden_only, openpi

    m = torch.nn.Dropout(0.5).train()
    x = torch.ones(64)
    regional._compile_forwards([m], False, regional.RANDOM_OPTIONS)
    twin = copy.copy(m).eval()
    with torch.no_grad():
        assert torch.equal(twin(x), x) and vars(twin)["forward"].owner is twin and vars(m)["forward"].owner is m

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Linear(4, 3)

        def forward(self, x, output_hidden_states=False):
            return {"logits": self.lm_head(x) * (2 if self.training else 1), "hidden_states": (x,)}

    model = Wrapper().train()
    assert hidden_only.apply(SimpleNamespace(model=model))
    twin = copy.copy(model).eval()
    assert vars(twin)["forward"].owner is twin
    out = twin(torch.ones(2, 4), output_hidden_states=True)
    assert torch.equal(out["logits"], model.lm_head(torch.ones(2, 4)))  # the copy's (eval) forward

    dit = _dit()
    assert condition_once.apply(_MarkingFramework(dit))
    twin = copy.copy(dit)
    assert vars(twin)["forward"].owner is twin and vars(dit)["forward"].owner is dit

    Framework = _prefix_framework()
    framework = Framework()
    assert openpi.one_pass(framework) and openpi.unused_views(framework)
    twin = copy.copy(framework)
    chain, function = [], vars(twin)["embed_prefix"]
    while function is not None:
        chain.append(function.owner is twin)
        function = function.replaced
    assert chain == [True, True], chain


# ------------------------------------------------------------------------------------------------------------------- #4
@check(4)
def _hidden_only_logits_in_the_forwards_context():
    """#4: logits that hidden_only computes when they are first read must be the ones the forward would have returned:
    computed in the forward's autocast, gradient and inference mode, whatever the reader's context; and reading them
    after the head's weights changed in place must raise instead of returning logits of other weights. On c3d0016 a
    forward under bf16 autocast read outside it gave fp32 logits with other values, a read under no_grad lost the
    head's gradient, and an inference-mode forward read outside inference mode raised."""
    from starVLA.fast import hidden_only

    model = _tiny("qwen3")
    inputs = _inputs(model, [(4, 4)] * 4)

    def forward():
        return model(**inputs, output_hidden_states=True, use_cache=False)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        autocast_reference = forward().logits
    grad_reference = forward().logits
    with torch.inference_mode():
        inference_reference = forward()
    inference_reference = inference_reference.logits
    assert hidden_only.apply(SimpleNamespace(model=model))
    forward()  # the first hidden-only call runs the default forward and decides that the head can be skipped

    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = forward()
    assert isinstance(out, hidden_only.HiddenOnlyOutput)
    logits = out.logits  # read outside autocast
    assert logits.dtype == autocast_reference.dtype == torch.bfloat16 and torch.equal(logits, autocast_reference)

    out = forward()
    with torch.no_grad():
        logits = out.logits  # first read under no_grad
    assert logits.requires_grad and torch.equal(logits, grad_reference), "the head's gradient was lost"
    logits.sum().backward()
    assert model.lm_head.weight.grad is not None

    with torch.inference_mode():
        out = forward()
    logits = out.logits  # read outside inference mode
    assert logits.is_inference() and torch.equal(logits, inference_reference)

    out = forward()
    with torch.no_grad():
        model.lm_head.weight.add_(1.0)  # an optimizer step between the forward and the first read
    try:
        out.logits
    except RuntimeError as error:
        assert "hidden_only" in str(error)
    else:
        raise AssertionError("logits of updated weights returned for an earlier forward")


@check("10b")
def _hidden_only_output_copy_and_equality():
    """#10, round 2: copy() of a hidden-only output keeps its logits and compares equal to the mapping it stands
    for, as ModelOutput's copy() and == do. On 0327444 copy() went to the wrapper's output without logits (logits
    None) and `out == dict(out)` was False."""
    from starVLA.fast import hidden_only

    model = _tiny("qwen3")
    inputs = _inputs(model, [(4, 4)] * 4)
    reference = model(**inputs, output_hidden_states=True, use_cache=False)
    assert hidden_only.apply(SimpleNamespace(model=model))
    model(**inputs, output_hidden_states=True, use_cache=False)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    assert isinstance(out, hidden_only.HiddenOnlyOutput)
    duplicate = out.copy()
    assert type(duplicate) is type(reference.copy()) and list(duplicate.keys()) == list(reference.keys())
    assert duplicate["logits"] is not None and torch.equal(duplicate["logits"], reference.logits)
    assert out == dict(out) and out == out


# ------------------------------------------------------------------------------------------------------------------ #11
@check(11)
def _hidden_only_trial_keeps_the_random_stream():
    """#11: when hidden_only's first call finds that the wrapper cannot run without its head (Gemma 2 soft-caps its
    logits), the default forward it falls back to must draw the same dropout masks as without the path: same logits,
    gradients and generator state. A wrapper that makes logits of its own without failing is detected too. On c3d0016
    the failed attempt had consumed the random stream, and the fallback's logits differed by 0.15."""
    from transformers import Gemma2Config, Gemma2ForCausalLM

    from starVLA.fast import hidden_only

    torch.manual_seed(0)
    config = Gemma2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=2, head_dim=8, max_position_embeddings=32,
                          attention_dropout=0.2)
    model = Gemma2ForCausalLM._from_config(config, attn_implementation="eager").train()
    ids = torch.tensor([[2, 4, 6, 8, 10], [3, 5, 7, 9, 11]])

    def step():
        model.zero_grad()
        torch.manual_seed(123)
        out = model(input_ids=ids, output_hidden_states=True, return_dict=True, use_cache=False)
        out.logits.square().mean().backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        return out.logits.detach().clone(), grads, torch.get_rng_state()

    reference = step()
    assert hidden_only.apply(SimpleNamespace(model=model))
    for _ in range(2):  # the failed trial, then the default forward
        logits, grads, state = step()
        assert torch.equal(logits, reference[0]) and torch.equal(state, reference[2]), "another random stream"
        assert grads.keys() == reference[1].keys() and all(torch.equal(grads[k], reference[1][k]) for k in grads)
    assert vars(model)["forward"].works is False

    class OwnLogits(torch.nn.Module):  # makes logits without its head's result, and does not fail without it
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Linear(4, 3)

        def forward(self, x, output_hidden_states=False, labels=None, return_dict=True):
            logits = self.lm_head(x)
            return {"logits": torch.zeros(2, 3) if logits is None else logits, "hidden_states": (x,)}

    vlm = SimpleNamespace(model=OwnLogits())
    x = torch.randn(2, 4)
    expected = OwnLogits.forward(vlm.model, x)["logits"]
    assert hidden_only.apply(vlm)
    assert torch.equal(vlm.model(x, output_hidden_states=True)["logits"], expected)  # the first call: the default
    try:  # it passed its head's output through then, so the head is skipped; its own logits are then caught
        vlm.model(x, output_hidden_states=True)
    except RuntimeError as error:
        assert "hidden_only" in str(error)
    else:
        raise AssertionError("logits that are not the head's were returned for a skipped head")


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
    assert vision_pos.apply(SimpleNamespace(model=model)) and vision_attn.apply(SimpleNamespace(model=model))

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
        fast.accelerate_framework(SimpleNamespace(model=SimpleNamespace(vlm=reused)))
        assert "forward" in vars(reused), "the new backbone was taken for a collected one"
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
    assert vars(model)["forward"].works is None, "a wrong input disabled compilation of this layer"
    model(torch.ones(2, 4))
    assert vars(model)["forward"].works is True
    other = torch.nn.Linear(4, 4)
    regional._compile_forwards(torch.nn.ModuleList([other]), False, regional.RANDOM_OPTIONS)
    other(torch.ones(2, 4))
    assert vars(other)["forward"].works is True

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

    def holding(*args, **kwargs):  # stands for the model's own forward, held open
        entered.set()
        assert release.wait(20)

    vars(model)["forward"].replaced = holding
    arguments = dict(batch_size=2, cache_position=torch.arange(4), kv_length=4,
                     attention_mask=torch.ones(2, 4, dtype=torch.long))

    import inspect

    if "q_length" in inspect.signature(masking_utils.ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]).parameters:
        arguments["q_length"] = 4  # transformers 5

    def mask():
        return masking_utils.ALL_MASK_ATTENTION_FUNCTIONS["sdpa"](**arguments)

    assert mask() is None
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(model)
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
    assert vision_attn.apply(SimpleNamespace(model=model))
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
    assert calls < _vision_attention_calls(reference.eval(), inputs)  # without dropout it batches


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


# ---------------------------------------------------------------------------------------------------------------------
def _run_in_subprocess(number):
    result = subprocess.run([sys.executable, os.path.abspath(__file__), str(number)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


def test_1_vision_attn_under_gradient_checkpointing():
    _run_in_subprocess(1)


def test_2_condition_once_needs_a_stated_repeat():
    _run_in_subprocess(2)


def test_2b_condition_once_mark_follows_the_graph_node():
    _run_in_subprocess("2b")


def test_3_compiled_copy_uses_its_own_weights():
    _run_in_subprocess(3)


def test_3b_shallow_copy_runs_the_copy():
    _run_in_subprocess("3b")


def test_4_hidden_only_logits_in_the_forwards_context():
    _run_in_subprocess(4)


def test_4b_hidden_only_output_lifecycle():
    _run_in_subprocess("4b")


def test_5_condition_once_in_two_threads():
    _run_in_subprocess(5)


def test_6_openpi_copy_uses_its_own_vlm():
    _run_in_subprocess(6)


def test_6b_one_pass_concurrent_calls():
    _run_in_subprocess("6b")


def test_7_vision_pos_follows_its_rotary_buffer():
    _run_in_subprocess(7)


def test_8_vision_paths_per_model():
    _run_in_subprocess(8)


def test_9_openpi_sdpa_per_module_in_threads():
    _run_in_subprocess(9)


def test_10_hidden_only_output_indexes_like_model_output():
    _run_in_subprocess(10)


def test_10b_hidden_only_output_copy_and_equality():
    _run_in_subprocess("10b")


def test_11_hidden_only_trial_keeps_the_random_stream():
    _run_in_subprocess(11)


def test_11b_hidden_only_first_call_has_no_side_effects():
    _run_in_subprocess("11b")


def test_12_compiled_forward_keeps_its_signature():
    _run_in_subprocess(12)


def test_13_openpi_compile_needs_deepspeed():
    _run_in_subprocess(13)


def test_13b_openpi_compile_follows_the_engine():
    _run_in_subprocess("13b")


def test_14_text_longest_sees_every_training_module():
    _run_in_subprocess(14)


def test_15_compiled_dropout_draws_eager_masks():
    _run_in_subprocess(15)


def test_16_explicit_mask_per_thread():
    _run_in_subprocess(16)


def test_18_compiled_copies_are_counted():
    _run_in_subprocess(18)


def test_19_no_closures_over_the_original():
    _run_in_subprocess(19)


def test_20_backbone_registry_holds_models_not_ids():
    _run_in_subprocess(20)


def test_21_compile_failures_stay_with_their_cause():
    _run_in_subprocess(21)


def test_22_vision_tables_follow_the_geometry():
    _run_in_subprocess(22)


def test_23_vision_probe_keys_and_dropout():
    _run_in_subprocess(23)


def test_24_every_replacement_keeps_its_signature():
    _run_in_subprocess(24)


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
