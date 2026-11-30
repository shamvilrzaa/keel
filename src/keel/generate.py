from __future__ import annotations

from collections.abc import Sequence

import torch

from keel.chat import Message, render
from keel.model import LoadedModel


@torch.no_grad()
def generate(
    lm: LoadedModel,
    conversations: Sequence[list[Message]],
    max_new_tokens: int = 64,
    batch_size: int = 8,
) -> list[str]:
    replies = []
    for start in range(0, len(conversations), batch_size):
        prompts = [render(lm.tokenizer, c) for c in conversations[start : start + batch_size]]
        inputs = lm.tokenizer(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(lm.device)
        output = lm.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=lm.tokenizer.pad_token_id,
        )
        new_tokens = output[:, inputs["input_ids"].shape[1] :]
        replies += [
            text.strip() for text in lm.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        ]
    return replies
