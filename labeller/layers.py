"""One small learned layer per label, on top of a frozen picture vector.

A layer is a logistic regression: p = sigmoid(bias + weight . x), where x is the 512 number picture vector.
Training standardises x, fits with strong regularisation (C=0.05) and balanced classes, then folds the
standardisation into the weights, so the runtime only needs the weight vector, the bias and a cut-off.

The cut-off is the part that makes the layer usable as a labeller: the smallest score at which the labels it
keeps are right at least `want` of the time, measured on out-of-fold predictions (a photo is never scored by
a layer that trained on it). A label with no such cut-off is dropped: it cannot be trusted at any threshold.
"""

from __future__ import annotations

import base64
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

C = 0.05
FOLDS = 5


def fit(X: np.ndarray, y: np.ndarray) -> tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
    clf.fit(scaler.transform(X), y)
    return scaler, clf


def proba(model: tuple[StandardScaler, LogisticRegression], X: np.ndarray) -> np.ndarray:
    scaler, clf = model
    return clf.predict_proba(scaler.transform(X))[:, 1]


def oof_proba(X: np.ndarray, y: np.ndarray, folds: int = FOLDS, seed: int = 3) -> np.ndarray:
    """Out-of-fold probabilities: every photo is scored by a layer that did not train on it."""
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        out[b] = proba(fit(X[a], y[a]), X[b])
    return out


def pick_cut(p: np.ndarray, y: np.ndarray, want: float, min_kept: int = 3) -> float | None:
    """The smallest probability at which the kept photos are right at least `want` of the time."""
    for t in np.unique(np.round(p, 3)):
        kept = p >= t
        if kept.sum() >= min_kept and y[kept].mean() >= want:
            return float(t)
    return None


def folded(scaler: StandardScaler, clf: LogisticRegression) -> tuple[np.ndarray, float]:
    """Fold the standardisation into the weights: sigmoid(b + w . x) on the raw (normalised) picture vector."""
    w = clf.coef_[0] / scaler.scale_
    b = float(clf.intercept_[0] - np.sum(clf.coef_[0] * scaler.mean_ / scaler.scale_))
    return w.astype(np.float32), b


def train_label(X: np.ndarray, y: np.ndarray, want: float) -> tuple[float, np.ndarray, float] | None:
    """(cut-off, weight, bias) for one label, or None when no cut-off reaches `want`."""
    cut = pick_cut(oof_proba(X, y), y, want)
    if cut is None:
        return None
    w, b = folded(*fit(X, y))
    return cut, w, b


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def encode(w: np.ndarray) -> str:
    return base64.b64encode(np.asarray(w, dtype="<f4").tobytes()).decode()


def decode(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype="<f4")
