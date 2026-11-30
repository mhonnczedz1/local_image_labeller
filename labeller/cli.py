"""Label photos from the command line.

  python -m labeller.cli PHOTO [PHOTO_OR_FOLDER ...] [--compare] [--json]

Default: the labels from the base model plus the added layers (the shipped labeller).
--compare: also show the base model alone (zero-shot, the same 229 labels, no training), side by side.
Run `python scripts/setup.py --no-demo` once first. Nothing is uploaded; everything runs on this machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .model_files import LABEL_TEXT, LAYERS, PICTURE_HALF
from .zero_shot import base_form, zero_shot_labels

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}


def expand(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        out += sorted(q for q in p.rglob("*") if q.suffix.lower() in EXTS) if p.is_dir() else [p]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Label photos on this machine with TinyCLIP 39M and learned layers.")
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--compare", action="store_true", help="also show the base model alone (zero-shot)")
    ap.add_argument("--json", action="store_true", help="machine readable output")
    a = ap.parse_args(argv)

    missing = [p for p in (PICTURE_HALF, LAYERS) + ((LABEL_TEXT,) if a.compare else ()) if not p.exists()]
    if missing:
        print("Missing files: " + ", ".join(str(m) for m in missing) + "\nRun: python scripts/setup.py --no-demo", file=sys.stderr)
        return 2

    from .clip import PictureEncoder
    from .tagger import Tagger

    tagger = Tagger.load(LAYERS)
    encoder = PictureEncoder()
    if a.compare:
        text = np.load(LABEL_TEXT).astype(np.float32)
        labels = json.loads(LAYERS.read_text())["labels"]
        bases = [base_form(l) for l in labels]

    results = []
    for path in expand(a.photos):
        x = encoder.images([path])[0].astype(np.float64)
        row = {"photo": str(path), "with_layers": [{"label": t.label, "p": round(t.p, 3), "fired": t.fired} for t in tagger.tag(x)]}
        if a.compare:
            row["base"] = [{"label": l, "cosine": round(s, 3)} for l, s in zero_shot_labels(x.astype(np.float32), text, labels, bases)]
        results.append(row)

    if a.json:
        print(json.dumps(results, indent=1))
        return 0
    for r in results:
        print(r["photo"])
        with_layers = [f"{t['label']} ({t['p']:.2f}{'' if t['fired'] else ', near miss'})" for t in r["with_layers"]]
        if a.compare:
            base = [f"{t['label']} ({t['cosine']:.2f})" for t in r["base"]]
            width = max(len(s) for s in base + ["Base model alone"]) + 3
            print(f"  {'Base model alone':<{width}}With the added layers")
            for i in range(max(len(base), len(with_layers))):
                left = base[i] if i < len(base) else ""
                right = with_layers[i] if i < len(with_layers) else ""
                print(f"  {left:<{width}}{right}")
        else:
            print("  " + ", ".join(with_layers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
