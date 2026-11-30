from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from keel.model import LoadedModel


def _batches(items: Sequence[str], size: int) -> list[Sequence[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


@torch.no_grad()
def residual_stream(
    lm: LoadedModel,
    prompts: Sequence[str],
    layers: Sequence[int] | None = None,
    batch_size: int = 8,
) -> np.ndarray:
    """Residual stream at the last prompt token, shape (prompts, layers, hidden).

    Layer 0 is the embedding output and layer k the output of the k-th block.
    """
    selected = list(range(lm.num_layers + 1)) if layers is None else list(layers)
    if any(not 0 <= layer <= lm.num_layers for layer in selected):
        raise ValueError(f"Layers must be between 0 and {lm.num_layers}")

    chunks = []
    for batch in _batches(prompts, batch_size):
        inputs = lm.tokenizer(
            list(batch), return_tensors="pt", padding=True, add_special_tokens=False
        ).to(lm.device)
        outputs = lm.model(**inputs, output_hidden_states=True)
        stacked = torch.stack([outputs.hidden_states[layer][:, -1, :] for layer in selected], 1)
        chunks.append(stacked.float().cpu().numpy())
    return np.concatenate(chunks, axis=0)
