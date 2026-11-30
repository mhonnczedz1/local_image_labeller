"""Chapter 4: train one layer per label.

For every label with at least MIN_POS positive photos in the answer key, train a layer and pick its cut-off
(see labeller/layers.py). Labels where no cut-off reaches the wanted precision are dropped.

Usage:
  python -m pipeline.train_layers --data VEC_DIR KEY.json [--data VEC_DIR2 KEY2.json ...] --out layers.json
        [--want 0.70] [--min-pos 8] [--strict "selfie=0.8,smiling=0.8"] [--skip outdoor,indoor]
        [--exclude-ids ids.txt] [--predict HELD_OUT_VEC_DIR --predictions predictions.json]

--data may be repeated: the photos of all datasets are trained together (for example the author's own photos
plus public stock photos). --strict raises the wanted precision for named labels. --exclude-ids keeps photos
(for example a held out test set) out of training. With --predict, the trained layers also name labels for
held out photos, written as {photo_id: [labels whose layer fires]}, ready for judge_batches.py.

Writes layers.json: {"model", "dim", "want", "members": [{"name", "label", "examples", "cut", "bias", "weight"}]}
where weight is the 512 float32 numbers, little endian, base64. `label` equals `name` until the export step merges
near duplicates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from labeller.layers import decode, encode, sigmoid, train_label
from pipeline.data import label_matrix, load_many, norm_label


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs=2, action="append", metavar=("VEC_DIR", "KEY"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--want", type=float, default=0.70)
    ap.add_argument("--min-pos", type=int, default=8)
    ap.add_argument("--strict", default="")
    ap.add_argument("--skip", default="")
    ap.add_argument("--exclude-ids", type=Path)
    ap.add_argument("--predict", type=Path)
    ap.add_argument("--predictions", type=Path)
    a = ap.parse_args()

    exclude = set(a.exclude_ids.read_text().split()) if a.exclude_ids else None
    X, ids, labs = load_many([(Path(v), Path(k)) for v, k in a.data], exclude)
    names, Y = label_matrix(labs)
    strict = {norm_label(k): float(v) for k, v in (p.split("=") for p in a.strict.split(",") if p)}
    skip = {norm_label(s) for s in a.skip.split(",") if s}
    tried = [j for j in range(len(names)) if Y[:, j].sum() >= a.min_pos and names[j] not in skip]
    print(f"{len(X)} photos, {Y.sum() / len(X):.1f} positive labels per photo, {len(names)} different labels, {len(tried)} with {a.min_pos}+ examples", flush=True)

    results = Parallel(n_jobs=-1)(delayed(train_label)(X, Y[:, j], strict.get(names[j], a.want)) for j in tried)
    members = []
    for j, r in zip(tried, results):
        if r is None:
            continue
        cut, w, b = r
        members.append({"name": names[j], "label": names[j], "examples": int(Y[:, j].sum()), "cut": cut, "bias": b, "weight": encode(w)})
    print(f"{len(members)} labels have a cut-off that reaches {a.want:.0%}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"model": "tinyclip-39m-vision-int8", "dim": 512, "want": a.want, "members": members}, separators=(",", ":")))

    if a.predict:
        h_ids = [l for l in (a.predict / "ids.txt").read_text().splitlines() if l]
        Xh = np.load(a.predict / "vectors.npy").astype(np.float64)
        W = np.stack([decode(m["weight"]) for m in members]).astype(np.float64)
        p = sigmoid(Xh @ W.T + np.array([m["bias"] for m in members]))
        cut = np.array([m["cut"] for m in members])
        pred = {pid: [members[j]["name"] for j in np.argsort(-(p[i] / cut)) if p[i, j] >= cut[j]] for i, pid in enumerate(h_ids)}
        per = np.array([len(v) for v in pred.values()])
        print(f"held out: {per.mean():.1f} labels per photo, {(per >= 3).mean():.0%} with 3 or more")
        (a.predictions or a.out.with_name("predictions.json")).write_text(json.dumps(pred))


if __name__ == "__main__":
    main()
