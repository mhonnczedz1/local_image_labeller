import numpy as np
import pytest

from labeller.zero_shot import MAX_K, base_form, pick, zero_shot_labels


def test_base_form_drops_articles_and_plural():
    assert base_form("a Selfie") == base_form("selfies") == "selfie"
    assert base_form("glass") == "glass"  # double s is not a plural


def test_pick_skips_duplicates_and_caps_at_five():
    rng = np.random.default_rng(0)
    text = rng.normal(size=(12, 512)).astype(np.float32)
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    text[1] = text[0]  # label 1 is a near duplicate of label 0
    labels = [f"label {i}" for i in range(12)]
    score = np.linspace(1, 0, 12)  # label 0 best, label 1 second
    chosen = pick(score, text, [base_form(l) for l in labels])
    assert chosen[0] == 0 and 1 not in chosen
    assert len(chosen) == MAX_K


def test_zero_shot_labels_returns_scored_pairs():
    rng = np.random.default_rng(1)
    text = rng.normal(size=(30, 512)).astype(np.float32)
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    labels = [f"thing {i}" for i in range(30)]
    out = zero_shot_labels(text[7], text, labels)
    assert out[0][0] == "thing 7" and abs(out[0][1] - 1.0) < 1e-5
    assert len(out) == MAX_K
