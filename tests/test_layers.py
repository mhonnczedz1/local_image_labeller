"""The layer training code on a synthetic dataset: no photos, no model, runs in seconds.

Photos are random unit vectors built from per-label directions plus noise, so layers can really learn them.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from labeller.layers import decode, encode, folded, fit, oof_proba, pick_cut, proba, sigmoid, train_label


def make_world(n=400, n_labels=6, dim=512, noise=0.6, seed=0):
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(n_labels, dim))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    Y = (rng.random((n, n_labels)) < 0.25).astype(int)
    X = Y @ dirs + noise * rng.normal(size=(n, dim)) / np.sqrt(dim) * 4
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X, Y


def test_pick_cut_reaches_wanted_precision():
    p = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    y = np.array([0, 0, 0, 1, 1, 1])
    cut = pick_cut(p, y, 0.9)
    assert cut == 0.6
    assert pick_cut(p, np.zeros(6, dtype=int), 0.9) is None


def test_folded_weights_match_the_fitted_model():
    X, Y = make_world()
    scaler, clf = fit(X, Y[:, 0])
    w, b = folded(scaler, clf)
    assert np.allclose(sigmoid(X @ w + b), proba((scaler, clf), X), atol=1e-4)


def test_encode_decode_round_trip():
    w = np.random.default_rng(3).normal(size=512).astype(np.float32)
    assert np.array_equal(decode(encode(w)), w)


def test_layers_learn_the_synthetic_labels():
    X, Y = make_world()
    r = train_label(X[:300], Y[:300, 0], 0.7)
    assert r is not None
    cut, w, b = r
    p = sigmoid(X[300:] @ w + b)
    kept = p >= cut
    assert kept.sum() > 0
    assert Y[300:, 0][kept].mean() >= 0.7


def test_train_script_end_to_end(tmp_path):
    X, Y = make_world(n=360)
    vec = tmp_path / "vec"
    vec.mkdir()
    np.save(vec / "vectors.npy", X.astype(np.float32))
    ids = [f"p{i}.jpg" for i in range(len(X))]
    (vec / "ids.txt").write_text("\n".join(ids) + "\n")
    key = {i: [f"label {j}" for j in np.flatnonzero(Y[r])] for r, i in enumerate(ids)}
    (tmp_path / "key.json").write_text(json.dumps(key))
    out = tmp_path / "layers.json"
    root = Path(__file__).resolve().parent.parent
    subprocess.run(
        [sys.executable, "-m", "pipeline.train_layers", "--data", str(vec), str(tmp_path / "key.json"), "--out", str(out),
         "--predict", str(vec), "--predictions", str(tmp_path / "pred.json")],
        check=True, cwd=root, capture_output=True,
    )
    layers = json.loads(out.read_text())
    assert len(layers["members"]) >= 4
    assert all(len(decode(m["weight"])) == 512 for m in layers["members"])
    assert len(json.loads((tmp_path / "pred.json").read_text())) == len(ids)
