"""Chapter 4: which labels really qualify? The honest, nested version.

For each label with at least FLOOR positives, five outer folds; inside each training part the cut-off is
picked from inner out-of-fold probabilities, then used on the held back fold. A label qualifies when the
labels it keeps in those held back folds are right at least the wanted share of the time. So a cut-off never
sees the photos it is scored on. Reports, for several wanted precisions and "used at least N times" tiers:
how many labels qualify and what they give per photo.

This is the table behind "27 labels clear 70%, but they only give 1.2 labels per photo".

Usage:
  python -m pipeline.qualify --data VEC_DIR KEY.json [--data ...] [--out table.md]
        [--wants 0.7,0.6,0.5] [--tiers 8,15,30,60] [--floor 12]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from labeller.layers import fit, pick_cut, proba
from pipeline.data import label_matrix, load_many


def nested(X: np.ndarray, y: np.ndarray, wants: tuple[float, ...]):
    """Held back probability per photo and, per wanted precision, the cut-off of the fold each photo sat in."""
    p = np.zeros(len(y))
    cuts = {w: np.full(len(y), 2.0) for w in wants}  # 2.0 is never reached: no cut-off found
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=1).split(X, y):
        inner = np.zeros(len(tr))
        for a, b in StratifiedKFold(4, shuffle=True, random_state=2).split(X[tr], y[tr]):
            inner[b] = proba(fit(X[tr][a], y[tr][a]), X[tr][b])
        p[te] = proba(fit(X[tr], y[tr]), X[te])
        for w in wants:
            c = pick_cut(inner, y[tr], w)
            cuts[w][te] = c if c is not None else 2.0
    return p, cuts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs=2, action="append", metavar=("VEC_DIR", "KEY"), required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--wants", default="0.7,0.6,0.5")
    ap.add_argument("--tiers", default="8,15,30,60")
    ap.add_argument("--floor", type=int, default=12)
    a = ap.parse_args()
    wants = tuple(float(w) for w in a.wants.split(","))
    tiers = [int(t) for t in a.tiers.split(",")]

    X, ids, labs = load_many([(Path(v), Path(k)) for v, k in a.data])
    names, Y = label_matrix(labs)
    tried = [j for j in range(len(names)) if Y[:, j].sum() >= a.floor]
    res = Parallel(n_jobs=-1)(delayed(nested)(X, Y[:, j], wants) for j in tried)
    rich = Y.sum(1) >= 3

    lines = [
        f"{len(X)} labeled photos, {len(names)} different labels, {len(tried)} with at least {a.floor} positives.", "",
        "| Wanted precision | Labels used at least | Tried | Qualify | Precision of kept labels | Kept per photo | Photos with 1+ | Photos with 3+ | Rich photos (3+ in the key) with 3+ |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for w in wants:
        kept = np.zeros((len(X), len(tried)), dtype=int)
        for c, (p, cuts) in enumerate(res):
            kept[:, c] = ((p >= cuts[w]) & (cuts[w] < 2.0)).astype(int)
        stats = []
        for c, j in enumerate(tried):
            g = kept[:, c] == 1
            prec = float(Y[g, j].mean()) if g.sum() >= 3 else float("nan")
            stats.append((int(Y[:, j].sum()), g.sum() >= 3 and prec >= w))
        for tier in tiers:
            n_tier = sum(1 for pos, _ in stats if pos >= tier)
            q = [c for c, (pos, ok) in enumerate(stats) if ok and pos >= tier]
            if not q:
                lines.append(f"| {w:.0%} | {tier} | {n_tier} | 0 | | | | | |")
                continue
            k, y = kept[:, q], Y[:, [tried[c] for c in q]]
            per = k.sum(1)
            lines.append(
                f"| {w:.0%} | {tier} | {n_tier} | {len(q)} | {(k & y).sum() / k.sum():.0%} | {per.mean():.1f} "
                f"| {(per >= 1).mean():.0%} | {(per >= 3).mean():.0%} | {(per[rich] >= 3).mean():.0%} |"
            )
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()
