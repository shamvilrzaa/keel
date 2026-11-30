from __future__ import annotations

from dataclasses import dataclass

import torch

from keel.model import LoadedModel


@dataclass(frozen=True)
class LensRow:
    layer: int
    tokens: list[str]
    probabilities: list[float]


@torch.no_grad()
def logit_lens(lm: LoadedModel, prompt: str, top_k: int = 3) -> list[LensRow]:
    """Decode the residual stream at every layer into next-token predictions."""
    inputs = lm.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(lm.device)
    hidden_states = lm.model(**inputs, output_hidden_states=True).hidden_states

    rows = []
    for layer, hidden in enumerate(hidden_states):
        last = hidden[:, -1, :]
        if layer < lm.num_layers:
            last = lm.final_norm(last)
        probabilities = torch.softmax(lm.unembed(last).float(), dim=-1)[0]
        top = torch.topk(probabilities, top_k)
        rows.append(
            LensRow(
                layer=layer,
                tokens=[lm.tokenizer.decode([i]) for i in top.indices.tolist()],
                probabilities=[round(p, 4) for p in top.values.tolist()],
            )
        )
    return rows
