import torch

from keel.chat import assistant, render, user
from keel.model import default_dtype, pick_device


def test_loaded_model_properties(lm):
    assert lm.num_layers == 3
    assert lm.hidden_size == 32
    assert len(lm.blocks) == 3
    assert lm.device.type == "cpu"
    assert lm.tokenizer.padding_side == "left"


def test_pick_device_respects_preference():
    assert pick_device("cpu").type == "cpu"


def test_default_dtype_per_device():
    assert default_dtype(torch.device("cpu")) == torch.float32
    assert default_dtype(torch.device("mps")) == torch.float16
    assert default_dtype(torch.device("cuda")) == torch.bfloat16


def test_render_multi_turn_conversation(lm):
    text = render(
        lm.tokenizer,
        [user("what is it ?"), assistant("paris ."), user("are you sure ?")],
    )
    assert text.count("<|user|>") == 2
    assert text.count("<|assistant|>") == 2
    assert text.endswith("<|assistant|>")
