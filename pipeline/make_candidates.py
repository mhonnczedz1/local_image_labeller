"""Chapter 5: the candidate lists for the yes or no pass.

For each photo, propose about 30 candidate labels from the big label list. A cloud labeler then answers yes
or no for every candidate ("is it clearly visible?"), and the yeses are the answer key (see chapter 4).
Candidates mix three sources, so the list is short but covers what the layers need to learn:

  12 best matching "priority" phrases (the phone photo phrases: selfie, wearing sunglasses, a receipt, ...)
  12 best by z-score against the reference photos (labels unusually strong for this photo compared with how
     they match the rest of the library, so common padding labels do not crowd out the specific ones)
   6 best raw matches over the whole list

Usage:
  python -m pipeline.make_candidates VEC_DIR LABELS.txt PRIORITY.txt PHOTO_DIR OUT_DIR [--n 900] [--skip ids.txt] [--seed 7]

Batch line format, 50 photos per file:   <photo_id> <path to the photo> | label; label; ...
Instruction given to the labeler (the protocol, paraphrased): "For each photo, read the picture, then for
every candidate say yes only if the label is clearly visible. Return {photo_id: [labels answered yes]}."
Each helper read one image at a time. The result files are the answer key for train_layers.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from labeller.clip import TinyClip

PRIORITY_N, ZSCORE_N, RAW_N = 12, 12, 6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("vec_dir", type=Path)
    ap.add_argument("labels", type=Path)
    ap.add_argument("priority", type=Path)
    ap.add_argument("photo_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--n", type=int, default=900)
    ap.add_argument("--skip", type=Path, help="photo ids that must not be sampled (a held out test set)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    labels = [l.strip() for l in a.labels.read_text().splitlines() if l.strip()]
    priority = [l.strip() for l in a.priority.read_text().splitlines() if l.strip()]
    prio_idx = np.array([labels.index(l) for l in priority if l in labels])
    ids = [l for l in (a.vec_dir / "ids.txt").read_text().splitlines() if l]
    X = np.load(a.vec_dir / "vectors.npy").astype(np.float32)
    T = TinyClip().label_vectors(labels).astype(np.float32)
    sim = X @ T.T
    z = (sim - sim.mean(0)) / (sim.std(0) + 1e-6)  # against the library itself

    skip = set(a.skip.read_text().split()) if a.skip else set()
    pool = [i for i, p in enumerate(ids) if p not in skip]
    np.random.RandomState(a.seed).shuffle(pool)  # a fixed order, so a later run can continue without overlap
    lines = []
    for i in pool[: a.n]:
        c1 = list(prio_idx[np.argsort(-sim[i][prio_idx])[:PRIORITY_N]])
        c2 = [j for j in np.argsort(-z[i])[:60] if j not in c1][:ZSCORE_N]
        c3 = [j for j in np.argsort(-sim[i])[:60] if j not in c1 and j not in c2][:RAW_N]
        lines.append(f"{ids[i]} {a.photo_dir / ids[i]} | " + "; ".join(labels[j] for j in c1 + c2 + c3))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for b in range(0, len(lines), 50):
        (a.out_dir / f"batch-{b // 50 + 1}.txt").write_text("\n".join(lines[b : b + 50]) + "\n")
    print(f"{len(lines)} photos in {(len(lines) + 49) // 50} batches")


if __name__ == "__main__":
    main()
