"""The no-training baseline: name a photo by matching its picture vector against label text vectors.

For one photo, rank the whole label list by the cosine between the picture vector and each label's text
vector, then take 3 to 5 labels that are truly different: a label is skipped when it is the same words
without the article (or a plural) as one already chosen, or when its text vector is closer than DUP to one
already chosen. This is the "zero shot" option of the experiments, and the base column of the demo.
"""

from __future__ import annotations

import re

import numpy as np

DUP = 0.90  # label text vectors closer than this count as the same thing
MIN_K, MAX_K = 3, 5


def base_form(label: str) -> str:
    """The label without articles and without a trailing plural s, for duplicate checks."""
    t = re.sub(r"[^a-z0-9 ]", " ", label.lower())
    words = [w for w in t.split() if w not in ("a", "an", "the")]
    if words and words[-1].endswith("s") and not words[-1].endswith("ss") and len(words[-1]) > 3:
        words[-1] = words[-1][:-1]
    return " ".join(words)


def pick(score: np.ndarray, text: np.ndarray, bases: list[str], floor: float = -9.0, cap: np.ndarray | None = None) -> list[int]:
    """Indices of 3 to 5 different labels for one photo. `score` is the per-label score for the photo."""
    chosen: list[int] = []
    for j in np.argsort(-score)[:400]:
        if cap is not None and cap[j] <= 0:
            continue
        if any(bases[j] == bases[c] or float(text[j] @ text[c]) > DUP for c in chosen):
            continue
        if len(chosen) >= MIN_K and score[j] < floor:
            break
        chosen.append(int(j))
        if len(chosen) == MAX_K:
            break
    return chosen


def zero_shot_labels(x: np.ndarray, text: np.ndarray, labels: list[str], bases: list[str] | None = None) -> list[tuple[str, float]]:
    """The base column: the 5 best different labels for a picture vector, with their cosine."""
    bases = bases or [base_form(l) for l in labels]
    sim = text @ x
    return [(labels[j], float(sim[j])) for j in pick(sim, text, bases)]
