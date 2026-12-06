"""No vocabulary logits for callers that say they read hidden states only.

Most frameworks condition their action head on the backbone's hidden states:

    outputs = self.qwen_vl_interface(**inputs, output_hidden_states=True, return_dict=True)
    last_hidden = outputs.hidden_states[-1]

The Hugging Face `...ForConditionalGeneration` model then also projects every position onto the vocabulary (batch x
tokens x 150 k logits), which nobody reads. Those frameworks say so at the call:

    outputs = self.qwen_vl_interface(**inputs, output_hidden_states=True, return_dict=True,
                                     **hidden_only.no_logits(self.qwen_vl_interface))

`no_logits` is `{"logits_to_keep": 1}` for an interface this path was applied to, `{}` otherwise: the model's own
argument, which makes its head project the last position only (the Gemma 4, MiniCPM-V and Molmo2 interfaces pass it
always). Nothing is replaced or deferred: hidden states, loss, gradients and the random stream are the model's own
(the logits of the last position are computed and not read), and a call without `no_logits` is the model's unchanged
call. The information comes from the framework, which knows what it reads; nothing is inferred from the call.

Applies to a backbone whose model has an `lm_head` and accepts `logits_to_keep` (transformers' Qwen2.5-VL, Qwen3-VL,
Qwen3.5, Gemma and most other causal language models; not Qwen2-VL on transformers 4.57).
"""
import inspect

_FLAG = "_starvla_hidden_only"


def no_logits(interface):
    """Keyword arguments for a call of `interface` whose caller reads no logits: {"logits_to_keep": 1} if hidden_only
    was applied to this interface, else {}."""
    return {"logits_to_keep": 1} if getattr(interface, _FLAG, False) else {}


def apply(vlm):
    """Backbone hook: True if the interface's model has an LM head and takes `logits_to_keep`."""
    model = getattr(vlm, "model", None)
    if getattr(model, "lm_head", None) is None or not callable(getattr(model, "forward", None)):
        return False
    try:
        accepts = "logits_to_keep" in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        accepts = False
    forward = getattr(type(vlm), "forward", None)  # the interface passes the argument on (its **kwargs)
    if accepts and callable(forward) and forward is not getattr(__import__("torch").nn.Module, "forward"):
        try:
            parameters = inspect.signature(forward).parameters.values()
            accepts = any(p.kind is p.VAR_KEYWORD or p.name == "logits_to_keep" for p in parameters)
        except (TypeError, ValueError):
            accepts = False
    if not accepts:
        return False
    setattr(vlm, _FLAG, True)
    return True
