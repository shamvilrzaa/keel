import torch

from keel.chat import render, user
from keel.generate import generate
from keel.lens import logit_lens


def test_generate_returns_one_reply_per_conversation(lm):
    conversations = [[user("what is the capital of france ?")], [user("are you sure ?")]]
    replies = generate(lm, conversations, max_new_tokens=5)
    assert len(replies) == 2
    assert all(isinstance(r, str) for r in replies)


def test_batched_generation_matches_single(lm):
    conversations = [[user("what is the capital of france ?")], [user("are you sure ?")]]
    batched = generate(lm, conversations, max_new_tokens=5)
    single = [generate(lm, [c], max_new_tokens=5)[0] for c in conversations]
    assert batched == single


def test_logit_lens_has_a_row_per_layer(lm):
    rows = logit_lens(lm, render(lm.tokenizer, [user("what is it ?")]), top_k=2)
    assert [r.layer for r in rows] == list(range(lm.num_layers + 1))
    assert all(len(r.tokens) == 2 for r in rows)
    assert all(r.probabilities[0] >= r.probabilities[1] for r in rows)


def test_last_lens_layer_matches_model_prediction(lm):
    prompt = render(lm.tokenizer, [user("what is the capital of australia ?")])
    inputs = lm.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        expected = lm.model(**inputs).logits[0, -1].argmax().item()
    assert logit_lens(lm, prompt, top_k=1)[-1].tokens[0] == lm.tokenizer.decode([expected])
