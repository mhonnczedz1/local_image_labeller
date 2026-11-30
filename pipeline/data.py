"""Loading training data for the layer scripts.

A dataset is a folder from embed_photos.py (vectors.npy and ids.txt) plus an answer key: a JSON file
{photo_id: [labels that are true for the photo]}. The key is the whole story of chapter 4: the training code
is identical whether the key lists a labeler's best 4 labels or its yes or no answer for every candidate.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np


def norm_label(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def load_set(vec_dir: Path, key_file: Path, exclude: set[str] | None = None) -> tuple[np.ndarray, list[str], list[set[str]]]:
    """Vectors, photo ids and label sets for the photos that have both a vector and a key entry."""
    ids = [l for l in (vec_dir / "ids.txt").read_text().splitlines() if l]
    X = np.load(vec_dir / "vectors.npy").astype(np.float64)
    key = json.loads(key_file.read_text())
    rows = [i for i, p in enumerate(ids) if p in key and not (exclude and p in exclude)]
    return X[rows], [ids[i] for i in rows], [{norm_label(l) for l in key[ids[i]]} for i in rows]


def load_many(specs: list[tuple[Path, Path]], exclude: set[str] | None = None) -> tuple[np.ndarray, list[str], list[set[str]]]:
    parts = [load_set(v, k, exclude) for v, k in specs]
    return np.vstack([p[0] for p in parts]), [i for p in parts for i in p[1]], [s for p in parts for s in p[2]]


def label_matrix(labs: list[set[str]]) -> tuple[list[str], np.ndarray]:
    names = sorted({l for s in labs for l in s})
    idx = {l: j for j, l in enumerate(names)}
    Y = np.zeros((len(labs), len(names)), dtype=int)
    for r, s in enumerate(labs):
        for l in s:
            Y[r, idx[l]] = 1
    return names, Y
