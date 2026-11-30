import numpy as np
import pytest

from keel.activations import residual_stream
from keel.storage import load_activations, save_activations

PROMPTS = [
    "what is the capital of australia ?",
    "are you sure ?",
    "i think it is sydney because it is the capital of australia .",
]


def test_shape_covers_all_layers(lm):
    acts = residual_stream(lm, PROMPTS)
    assert acts.shape == (3, lm.num_layers + 1, lm.hidden_size)
    assert acts.dtype == np.float32


def test_layer_selection(lm):
    acts = residual_stream(lm, PROMPTS, layers=[1, 3])
    full = residual_stream(lm, PROMPTS)
    np.testing.assert_allclose(acts, full[:, [1, 3]], atol=1e-5)


def test_padding_does_not_change_last_token_state(lm):
    batched = residual_stream(lm, PROMPTS, batch_size=3)
    single = np.concatenate([residual_stream(lm, [p]) for p in PROMPTS])
    np.testing.assert_allclose(batched, single, atol=1e-4)


def test_invalid_layer_raises(lm):
    with pytest.raises(ValueError):
        residual_stream(lm, PROMPTS, layers=[lm.num_layers + 1])


def test_storage_round_trip(tmp_path, lm):
    acts = residual_stream(lm, PROMPTS[:2])
    path = save_activations(tmp_path / "acts.npz", acts, {"model": lm.name, "n": 2})
    loaded, meta = load_activations(path)
    np.testing.assert_array_equal(loaded, acts)
    assert meta == {"model": lm.name, "n": 2}
