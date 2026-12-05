"""The Wan backbone's text encoder on the prompt's tokens instead of 512 padded positions.

Every training step the Wan interface encodes the batch's instructions with UMT5-XXL (4.7 B parameters), padded to a
fixed 512 tokens, and then keeps only each instruction's own tokens and replaces every other position with zeros
(Wan's text conditioning format). A LIBERO instruction has about 20 tokens: nearly all of the encoder's work is on
padding whose result is thrown away.

Here the instructions are padded to the longest one of the batch instead, and the result is padded back to 512 with
zeros exactly as upstream does. The padding positions are masked keys in every attention layer (their weight after
the softmax is exactly zero) and UMT5's relative position bias depends on the distance between two tokens only, so
every kept position has the same value as upstream's up to the order of the sums over the sequence: a rounding-level
change, not an exact one.

Applies only where the interface's encoder is the code described above (checked on its source); Cosmos-Predict2
keeps its padded T5 outputs, which depend on the padding length, and is left alone.

Upstream leaves UMT5 in training mode during training, with its dropout (rate 0.1) active. Dropout on fewer positions
draws other masks and moves the random stream for everything after it, so while any module of the encoder is in
training mode (the encoder itself, or a dropout or attention module switched back to training under an encoder in
eval mode) the upstream encoding runs unchanged: in training as upstream configures it this path does nothing; it
applies to evaluation and inference (and to a recipe that puts the whole text encoder in eval mode).
"""
import inspect

import torch

from starVLA.fast import _owned

_UPSTREAM_MARKERS = ('padding="max_length"', "embeds[:seq_len]", "new_zeros(max_length - embeds.size(0)")


def _zero_padded_upstream(backbone):
    encode = getattr(type(backbone), "_encode_text", None)
    if encode is None or getattr(encode, "_starvla_text_longest", False):
        return encode is not None
    try:
        source = inspect.getsource(encode)
    except (OSError, TypeError):
        return False
    return all(marker in source for marker in _UPSTREAM_MARKERS)


def _active_dropout(module):
    """May the encoder draw random numbers? True if any of its modules is in training mode: the parent's flag says
    nothing about its children (`encoder.eval()` followed by `dropout.train()` for Monte Carlo dropout), and UMT5
    applies dropout both through nn.Dropout modules and functionally, gated by its attention modules' own flags.
    One pass over the encoder's modules per call: in training the encoder itself ends it; in eval mode it reads the
    flag of every module (UMT5-XXL: 486 modules, about 0.5 ms of host time on a busy CPU)."""
    if module.training:
        return True
    return any(child is not None and _active_dropout(child) for child in module._modules.values())


class _LongestText(_owned.Owned):
    """The interface's _encode_text, replaced on the instance; holds the backbone (a deep or shallow copy of it
    encodes with its own text encoder)."""

    _starvla_text_longest = True
    _method_name = "_encode_text"
    reported = False

    def __init__(self, owner):
        self.owner = owner
        self.replaced = vars(owner).get("_encode_text")

    def original(self, *args, **kwargs):
        if self.replaced is not None:
            return self.replaced(*args, **kwargs)
        return type(self.owner)._encode_text(self.owner, *args, **kwargs)

    def __call__(self, instructions, max_length=512):
        backbone = self.owner
        if _active_dropout(backbone.text_encoder):  # other dropout masks, another random stream: keep upstream's
            if not self.reported:
                self.reported = True
                print(f"[starVLA.fast] text_longest: not applicable while a module of the text encoder is in training "
                      f"mode (its dropout would draw other masks on fewer positions); upstream's {max_length}-token "
                      f"encoding runs", flush=True)
            return self.original(instructions, max_length=max_length)
        device = next(backbone.text_encoder.parameters()).device
        text_inputs = backbone.tokenizer(
            instructions,
            padding="longest",
            max_length=max_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        ).to(device)
        attention_mask = text_inputs.attention_mask
        seq_lens = attention_mask.gt(0).sum(dim=1).long()
        with torch.no_grad():
            text_embeds = backbone.text_encoder(
                input_ids=text_inputs.input_ids,
                attention_mask=attention_mask,
            ).last_hidden_state
        text_embeds = [embeds[:seq_len] for embeds, seq_len in zip(text_embeds, seq_lens)]
        text_embeds = torch.stack(
            [torch.cat([embeds, embeds.new_zeros(max_length - embeds.size(0), embeds.size(1))]) for embeds in text_embeds],
            dim=0,
        )
        return text_embeds.to(dtype=torch.bfloat16)


def text_longest(backbone):
    """Backbone hook: True if the backbone is Wan's interface and its text encoding was replaced."""
    if not all(hasattr(backbone, name) for name in ("tokenizer", "text_encoder")) or not _zero_padded_upstream(backbone):
        return False
    if getattr(backbone._encode_text, "_starvla_text_longest", False):
        return True
    _owned.install(backbone, "_encode_text", _LongestText(backbone))
    return True


# ---------------------------------------------------------------------------------------------- video_prep
# video_prep (exact): the observation images of a world-model backbone (Wan, Cosmos-Predict2) resized and normalized
# in the data-loader workers. The implementation is `prepare_videos_in_workers` in starVLA/dataloader/worker_prep.py
# (described there); these are its entries in the fast-path registry.
from starVLA.dataloader import worker_prep as _worker_prep  # noqa: E402
from starVLA.dataloader.worker_prep import video_stats  # noqa: E402, F401


def video_prep(backbone):
    """Backbone hook: a world-model interface that preprocesses each sample with its VideoProcessor at a fixed size
    gets the tensors the data-loader workers made."""
    return _worker_prep.prepare_videos_in_workers(backbone)


def video_collate(cfg, collate_fn):
    """Data hook: the collate function for the workers; `collate_fn` itself when no backbone was set up."""
    return _worker_prep.video_collate(cfg, collate_fn)
