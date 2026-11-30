"""Chapter 6: package the trained layers for shipping.

Takes the layers from train_layers.py and writes the one file the runtime reads, content_layers.json:

  - near duplicate labels are merged (config: pipeline/config/label-merge.json). "scooter", "moped",
    "motorbike" and "motorcycle" become one label "motorcycle" with four members; the merged label fires when
    any member fires and ranks by its best member. Labels that are too broad to be useful ("outdoor",
    "indoor", "standing", "light"...) are dropped. The config also lists the document like labels and the
    top-up settings (minimum 3, maximum 5, floor 0.3).
  - optionally, a Documents layer: one more layer trained on a photo level "is this a document" key, with its
    precision and recall measured by 5 fold cross validation repeated over 5 seeds. (It is used by a host app
    to fill a Documents folder; the label tagger itself does not read it.)
  - optionally, the picture half of the base model, cut out of the combined file (about 40 MB of the 85 MB).

The standardisation is already folded into each weight vector, so the runtime needs only: for every member,
p = sigmoid(bias + weight . x), fires at p >= cut.

Usage:
  python -m pipeline.export_layers LAYERS.json OUT_DIR [--config pipeline/config/label-merge.json]
        [--documents VEC_DIR KEY.json [--documents-label documents]] [--picture-half]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from labeller.layers import encode, fit, folded, oof_proba, proba
from labeller.model_files import COMBINED
from pipeline.data import load_set, norm_label

ROOT = Path(__file__).resolve().parent.parent


def documents_layer(vec_dir: Path, key: Path, label: str) -> tuple[dict, str]:
    X, ids, labs = load_set(vec_dir, key)
    y = np.array([norm_label(label) in s for s in labs], dtype=int)
    tp = fp = fn = 0.0
    for seed in (1, 2, 3, 4, 5):
        g = oof_proba(X, y, seed=seed) >= 0.5
        t = y.astype(bool)
        tp += np.sum(g & t)
        fp += np.sum(g & ~t)
        fn += np.sum(~g & t)
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    w, b = folded(*fit(X, y))
    layer = {"threshold": 0.5, "bias": b, "weight": encode(w), "trainedOn": int(len(y)), "documents": int(y.sum())}
    return layer, f"Documents layer ({len(y)} photos, {int(y.sum())} documents), 5 fold cross validation x 5 seeds: precision {prec:.0%}, recall {rec:.0%}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("layers", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--config", type=Path, default=ROOT / "pipeline" / "config" / "label-merge.json")
    ap.add_argument("--documents", nargs=2, metavar=("VEC_DIR", "KEY"))
    ap.add_argument("--documents-label", default="documents")
    ap.add_argument("--picture-half", action="store_true")
    a = ap.parse_args()

    cfg = json.loads(a.config.read_text())
    canon = {m: g for g, ms in cfg["merge"].items() for m in ms}
    skip = {norm_label(s) for s in cfg["skip"]}
    layers = json.loads(a.layers.read_text())
    members = []
    for m in layers["members"]:
        if m["name"] in skip:
            continue
        members.append({**m, "label": canon.get(m["name"], m["name"])})
    labels = sorted({m["label"] for m in members})
    asset = {
        "version": 1, "model": layers["model"], "dim": layers["dim"],
        "minLabels": cfg["minLabels"], "maxLabels": cfg["maxLabels"], "floor": cfg["floor"], "docLike": cfg["docLike"],
        "labels": labels, "members": members,
    }
    report = [f"- Labels shipped: {len(labels)} (from {len(layers['members'])} trained layers, merged, {len(cfg['skip'])} too broad labels skipped)"]
    if a.documents:
        asset["documents"], line = documents_layer(Path(a.documents[0]), Path(a.documents[1]), a.documents_label)
        report.append("- " + line)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = a.out_dir / "content_layers.json"
    out.write_text(json.dumps(asset, separators=(",", ":")))
    report.append(f"- Layer file: {out.stat().st_size / 1e6:.2f} MB")
    if a.picture_half:
        report.append(f"- Picture model: {extract_picture_half(a.out_dir / 'clip_vision_int8.onnx') / 1e6:.1f} MB (combined file {COMBINED.stat().st_size / 1e6:.1f} MB)")
    print("\n".join(report))


def extract_picture_half(dst: Path, src: Path = COMBINED) -> int:
    """Cut the picture half out of the combined int8 file. Returns its size in bytes."""
    import onnx
    from onnx import utils as onnx_utils

    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx_utils.extract_model(str(src), str(dst), ["pixel_values"], ["image_embeds"])
    onnx.checker.check_model(str(dst))
    return dst.stat().st_size


if __name__ == "__main__":
    main()
