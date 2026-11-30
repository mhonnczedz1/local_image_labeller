"""Chapter 5: apply trained layers to picture vectors, with or without the top-up rule.

Reads layers (layers.json from train_layers.py, or the shipped content_layers.json) and a folder of picture
vectors from embed_photos.py, and writes {photo_id: [labels]} for the judge scripts.

Usage:
  python -m pipeline.tag_photos LAYERS.json VEC_DIR OUT.json [--min-labels 3] [--max-labels 5] [--floor 0.3]

--min-labels 0 switches the top-up off, which is how the "before" half of the top-up comparison is made.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from labeller.tagger import Tagger


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("layers", type=Path)
    ap.add_argument("vec_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--min-labels", type=int)
    ap.add_argument("--max-labels", type=int)
    ap.add_argument("--floor", type=float)
    a = ap.parse_args()

    asset = json.loads(a.layers.read_text())
    for key, val in (("minLabels", a.min_labels), ("maxLabels", a.max_labels), ("floor", a.floor)):
        if val is not None:
            asset[key] = val
    tagger = Tagger(asset)
    ids = [l for l in (a.vec_dir / "ids.txt").read_text().splitlines() if l]
    X = np.load(a.vec_dir / "vectors.npy").astype(np.float64)
    out = {pid: tagger.tags(x) for pid, x in zip(ids, X)}
    per = np.array([len(v) for v in out.values()])
    print(f"{len(ids)} photos: {per.mean():.1f} labels per photo, {(per >= 3).mean():.0%} with 3 or more, {(per == 0).mean():.0%} with none")
    a.out.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
