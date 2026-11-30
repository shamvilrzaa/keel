from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def save_activations(path: Path, activations: np.ndarray, metadata: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, activations=activations, metadata=json.dumps(metadata))
    return path


def load_activations(path: Path) -> tuple[np.ndarray, dict]:
    with np.load(path) as data:
        return data["activations"], json.loads(str(data["metadata"]))
