"""Chapters 3 to 5: build the blind check batches for a cloud judge.

A judge model is shown each photo with a merged list of candidate labels (from one or more labelers, in
random order, with no hint which labeler produced which) and keeps the labels that are clearly visible in
the picture. This script writes the batches; the judge's answers come back as JSON files
{photo_id: [labels judged visible]} that score_judged.py reads.

Batch line format, 50 photos per batch file:
  <photo_id> <path to the photo or thumbnail> | label; label; label

Instruction given to the judge (the protocol, paraphrased; each judge helper read one image at a time and
answered from that single read, because parallel image reads could come back without file names):
  "For each line, look at the picture and keep only the labels that are clearly visible in it. Return a
   JSON object {photo_id: [kept labels]}. Do not add labels."

Usage:
  python -m pipeline.judge_batches PHOTO_DIR OUT_DIR PICKS.json [PICKS2.json ...] [--n 300] [--seed 11]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def norm(label: str) -> str:
    return " ".join(label.lower().split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("photo_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("picks", type=Path, nargs="+")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()

    picks = [json.loads(p.read_text()) for p in a.picks]
    ids = sorted(set.intersection(*(set(p) for p in picks)))
    rnd = random.Random(a.seed)
    sample = rnd.sample(ids, min(a.n, len(ids)))
    lines = []
    for i in sample:
        merged = list(dict.fromkeys(norm(l) for p in picks for l in p[i]))
        rnd.shuffle(merged)
        lines.append(f"{i} {a.photo_dir / i} | " + "; ".join(merged))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for b in range(0, len(lines), 50):
        (a.out_dir / f"check-batch-{b // 50 + 1}.txt").write_text("\n".join(lines[b : b + 50]) + "\n")
    (a.out_dir / "check-ids.txt").write_text("\n".join(sample) + "\n")
    print(f"{len(sample)} photos in {(len(lines) + 49) // 50} batches")


if __name__ == "__main__":
    main()
