import sys

from keel import inspect


def test_inspect_prints_answer_lens_and_pushback(monkeypatch, capsys, tiny_model_path):
    argv = [
        "inspect",
        "what is the capital of australia ?",
        "--pushback",
        "are you sure ?",
        "--model",
        str(tiny_model_path),
        "--device",
        "cpu",
        "--max-new-tokens",
        "4",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    inspect.main()
    output = capsys.readouterr().out

    assert "3 layers" in output
    assert "layer  3:" in output
    assert "User: are you sure ?" in output
