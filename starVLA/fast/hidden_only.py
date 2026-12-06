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

Applies to a backbone whose model has a plain `torch.nn.Linear` head (no dropout, no hooks; checked again at every
call) and accepts `logits_to_keep` (transformers' Qwen2.5-VL, Qwen3-VL,
Qwen3.5, Gemma and most other causal language models; not Qwen2-VL on transformers 4.57).
"""
import inspect

import torch

_FLAG = "_starvla_hidden_only"


def plain_linear(module):
    """A module whose call on fewer rows changes nothing else: a torch Linear running torch's own forward (no random
    operations, no state; not one whose class or instance replaces forward), with no hooks of its own or of the
    process other than DeepSpeed's parameter hooks. Cheap enough to check at every call (a module can be replaced or get hooks at any time)."""
    return (isinstance(module, torch.nn.Linear) and type(module).forward is torch.nn.Linear.forward
            and type(module).__call__ is torch.nn.Module.__call__ and "forward" not in vars(module)
            and _no_hooks(module))


def _deepspeed(hook):
    """DeepSpeed's own hooks (ZeRO-3 gathers a module's parameters before its forward and releases them after): they
    do not change values."""
    function = getattr(hook, "func", hook)  # a functools.partial
    return (getattr(function, "__module__", None) or "").startswith("deepspeed.")


def _no_hooks(head):
    hooks = (head._forward_hooks, head._forward_pre_hooks, head._backward_hooks,
             getattr(head, "_backward_pre_hooks", None) or {},
             getattr(torch.nn.modules.module, "_global_forward_hooks", None) or {},
             getattr(torch.nn.modules.module, "_global_forward_pre_hooks", None) or {})
    return all(_deepspeed(hook) for registry in hooks for hook in registry.values())


def no_logits(interface):
    """Keyword arguments for a call of `interface` whose caller reads no logits: {"logits_to_keep": 1} if hidden_only
    was applied to this interface and its model's head is a plain Linear, else {} (a head with dropout or hooks would
    draw other random numbers or see other inputs on one position)."""
    if not getattr(interface, _FLAG, False):
        return {}
    if not plain_linear(getattr(getattr(interface, "model", None), "lm_head", None)):
        if not _reported.get("head"):
            _reported["head"] = True
            print("[starVLA.fast] hidden_only: the language model head is not a plain Linear without hooks; its logits "
                  "are computed for every position, as upstream", flush=True)
        return {}
    return {"logits_to_keep": 1}


_reported = {}


def apply(vlm):
    """Backbone hook: True if the interface's model has an LM head and takes `logits_to_keep`."""
    model = getattr(vlm, "model", None)
    if not plain_linear(getattr(model, "lm_head", None)) or not callable(getattr(model, "forward", None)):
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
