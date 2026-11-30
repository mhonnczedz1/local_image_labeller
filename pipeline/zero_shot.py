"""Chapter 3: the no-training capacity test. What can TinyCLIP name on its own?

Ranks a label list for every photo (picture vector against label text vectors) and keeps 3 to 5 different
labels per photo, under three scoring options:

  raw           the cosine itself
  zscore        a label's cosine compared with how that label scores on all photos (so a label that matches
                every photo does not crowd out the rest)
  zscore_cap30  as zscore, but each label may be used on at most 30 photos (best matches get it first)

It reports how many different labels come out and how many photos get 3 or more. Whether those labels are
actually visible in the photos is a separate question, answered by a judge (see judge_batches.py and
score_judged.py).

Usage:
  python -m pipeline.zero_shot VECTORS_DIR LABELS.txt OUT_DIR
VECTORS_DIR comes from embed_photos.py. LABELS.txt has one label per line. Writes OUT_DIR/<option>.json
({photo: [labels]}), OUT_DIR/<option>.scores.json (the score of each label, same order) and OUT_DIR/summary.md.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

from labeller.clip import TinyClip
from labeller.zero_shot import base_form, pick


def main() -> None:
    vec_dir, labels_file, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    labels = [l.strip() for l in labels_file.read_text().splitlines() if l.strip()]
    ids = [l for l in (vec_dir / "ids.txt").read_text().splitlines() if l]
    X = np.load(vec_dir / "vectors.npy").astype(np.float32)
    assert len(ids) == len(X)

    cache = out_dir / "label-text.npy"
    out_dir.mkdir(parents=True, exist_ok=True)
    if cache.exists() and len(np.load(cache)) == len(labels):
        T = np.load(cache)
    else:
        T = TinyClip().label_vectors(labels).astype(np.float32)
        np.save(cache, T)
    bases = [base_form(l) for l in labels]

    sim = X @ T.T
    z = (sim - sim.mean(0)) / (sim.std(0) + 1e-6)
    options = {"raw": (sim, -9.0, False), "zscore": (z, 2.0, False), "zscore_cap30": (z, 2.0, True)}

    rows = ["| Option | Different labels used | Used 3+ times | Used 10+ times | Used 30+ times | Labels per photo | Photos with 3+ |", "|---|---|---|---|---|---|---|"]
    for name, (score, floor, capped) in options.items():
        cap = np.full(len(labels), 30, dtype=int) if capped else None
        photo_order = np.argsort(-score.max(1)) if capped else range(len(X))
        picks: dict[str, list[str]] = {}
        scores: dict[str, list[float]] = {}
        for i in photo_order:
            chosen = pick(score[i], T, bases, floor, cap)
            if cap is not None:
                for j in chosen:
                    cap[j] -= 1
            picks[ids[i]] = [labels[j] for j in chosen]
            scores[ids[i]] = [float(score[i][j]) for j in chosen]
        counts = collections.Counter(l for v in picks.values() for l in v)
        per = np.array([len(v) for v in picks.values()])
        rows.append(
            f"| {name} | {len(counts)} | {sum(c >= 3 for c in counts.values())} | {sum(c >= 10 for c in counts.values())} "
            f"| {sum(c >= 30 for c in counts.values())} | {per.mean():.1f} | {(per >= 3).mean() * 100:.0f}% |"
        )
        (out_dir / f"{name}.json").write_text(json.dumps(picks))
        (out_dir / f"{name}.scores.json").write_text(json.dumps(scores))
        print(rows[-1], flush=True)
    (out_dir / "summary.md").write_text(f"{len(X)} photos, {len(labels)} labels.\n\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
