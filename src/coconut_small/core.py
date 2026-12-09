"""Slow, differentiable Coconut correctness reference (no KV cache)."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class CoconutOutput:
    logits: Tensor
    loss: Tensor | None
    thought_states: tuple[Tensor, ...]


class CoconutReference(nn.Module):
    """One aligned latent span per batch, or no latent span.

    Labels are unshifted. Pass -100 for non-target positions such as questions;
    this wrapper also ignores padding, both delimiters and thought slots,
    matching the upstream curriculum.
    """

    def __init__(self, model: nn.Module, *, thought_id: int, start_id: int, end_id: int):
        super().__init__()
        if any(type(i) is not int or i < 0 for i in (thought_id, start_id, end_id)):
            raise ValueError("marker IDs must be nonnegative integers")
        if len({thought_id, start_id, end_id}) != 3:
            raise ValueError("marker IDs must be distinct")
        self.model = model
        self.thought_id, self.start_id, self.end_id = thought_id, start_id, end_id

    def _positions(self, ids: Tensor, mask: Tensor) -> tuple[int, ...]:
        markers = []
        for row, valid in zip(ids.tolist(), mask.tolist()):
            n = sum(valid)
            if not n or valid != [True] * n + [False] * (len(row) - n):
                raise ValueError("only nonempty right-padded sequences are supported")
            row = row[:n]
            start = [i for i, x in enumerate(row) if x == self.start_id]
            end = [i for i, x in enumerate(row) if x == self.end_id]
            thoughts = tuple(i for i, x in enumerate(row) if x == self.thought_id)
            if start or end or thoughts:
                if (len(start) != 1 or len(end) != 1 or start[0] >= end[0]
                        or thoughts != tuple(range(start[0] + 1, end[0]))):
                    raise ValueError("expected one contiguous start/thoughts/end span")
            markers.append(thoughts)
        if any(x != markers[0] for x in markers):
            raise ValueError("thought positions must align within a batch")
        return markers[0]

    def _decode(self, embeds: Tensor, mask: Tensor):
        return self.model(inputs_embeds=embeds, attention_mask=mask,
                          use_cache=False, output_hidden_states=True, return_dict=True)

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None,
                labels: Tensor | None = None, *, replace_thoughts: bool = True) -> CoconutOutput:
        if input_ids.ndim != 2 or not all(input_ids.shape) or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be nonempty [batch, sequence] torch.long")
        if attention_mask is None:
            mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            if attention_mask.shape != input_ids.shape or attention_mask.device != input_ids.device:
                raise ValueError("attention_mask must match input_ids shape and device")
            if not torch.all((attention_mask == 0) | (attention_mask == 1)):
                raise ValueError("attention_mask must be binary")
            mask = attention_mask.bool()
        embedding = self.model.get_input_embeddings()
        n_embed = embedding.weight.shape[0]
        if max(self.thought_id, self.start_id, self.end_id) >= n_embed:
            raise ValueError("marker ID is outside input embeddings; resize the tokenizer/model pair")
        if torch.any((input_ids < 0) | (input_ids >= n_embed)):
            raise ValueError("input ID is outside input embeddings")
        positions = self._positions(input_ids, mask)
        embeds = embedding(input_ids)
        states = []
        if replace_thoughts:
            for p in positions:
                prefix = self._decode(embeds[:, :p], mask[:, :p])
                state = prefix.hidden_states[-1][:, -1, :]
                if state.shape != embeds[:, p, :].shape:
                    raise ValueError("last hidden-state width does not match input embedding width")
                state = state.to(dtype=embeds.dtype)
                # Concatenate rather than updating in place: backprop traverses earlier thoughts.
                states.append(state)
                embeds = torch.cat((embeds[:, :p], state[:, None, :], embeds[:, p + 1:]), dim=1)
        logits = self._decode(embeds, mask).logits
        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape or labels.dtype != torch.long or labels.device != input_ids.device:
                raise ValueError("labels must match input_ids shape, dtype and device")
            targets = labels.masked_fill(~mask | (input_ids == self.thought_id) |
                                        (input_ids == self.start_id) | (input_ids == self.end_id), -100)[:, 1:]
            active = targets != -100
            if not torch.any(active):
                raise ValueError("labels contain no supervised next-token targets")
            if torch.any(active & ((targets < 0) | (targets >= logits.shape[-1]))):
                raise ValueError("supervised target is outside output vocabulary")
            loss = F.cross_entropy(logits[:, :-1, :][active].float(), targets[active])
        return CoconutOutput(logits=logits, loss=loss, thought_states=tuple(states))
