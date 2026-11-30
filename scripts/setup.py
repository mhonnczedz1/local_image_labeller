"""One command to get everything the CLI and the demo need, from public sources only. Safe to re-run.

  python scripts/setup.py              # model, picture half, label text vectors, demo files
  python scripts/setup.py --no-demo    # only what the Python CLI needs

Steps:
  1. Download the base model (TinyCLIP 39M, int8, 85 MB, MIT) from huggingface.co into models/.
  2. Cut out its picture half (40 MB): the part that runs on every photo.
  3. Compute the text vectors of the shipped labels ("a photo of X"), for the base column of the comparison.
     The browser never needs the text half of the model.
  4. Copy the demo's files into demo/assets/.
  5. Download onnxruntime-web (the browser runtime) from registry.npmjs.org into demo/vendor/.

Nothing is sent anywhere except the downloads above. Photos are never uploaded.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from labeller import model_files as mf  # noqa: E402

ORT_WEB_VERSION = "1.31.1"  # MIT; the WebAssembly only build, single threaded, so the page needs no special headers
ORT_WEB_FILES = ("ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm")


def step_model() -> None:
    if mf.COMBINED.exists():
        print(f"model: already at {mf.COMBINED}")
    else:
        print("model: downloading TinyCLIP 39M (int8) from huggingface.co ...")
        mf.fetch()
    if mf.PICTURE_HALF.exists():
        print(f"picture half: already at {mf.PICTURE_HALF}")
    else:
        from pipeline.export_layers import extract_picture_half

        size = extract_picture_half(mf.PICTURE_HALF)
        print(f"picture half: {size / 1e6:.1f} MB")


def step_label_text() -> np.ndarray:
    labels = json.loads(mf.LAYERS.read_text())["labels"]
    if mf.LABEL_TEXT.exists() and len(np.load(mf.LABEL_TEXT)) == len(labels):
        print(f"label text vectors: already at {mf.LABEL_TEXT}")
        return np.load(mf.LABEL_TEXT)
    from labeller.clip import TinyClip

    T = TinyClip().label_vectors(labels).astype(np.float32)
    np.save(mf.LABEL_TEXT, T)
    print(f"label text vectors: {T.shape[0]} labels")
    return T


def step_demo_assets(T: np.ndarray) -> None:
    assets = ROOT / "demo" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(mf.PICTURE_HALF, assets / "clip_vision_int8.onnx")
    shutil.copyfile(mf.LAYERS, assets / "content_layers.json")
    (assets / "label_text.bin").write_bytes(np.ascontiguousarray(T, dtype="<f4").tobytes())
    print(f"demo assets: {assets}")


def step_vendor() -> None:
    vendor = ROOT / "demo" / "vendor"
    if all((vendor / f).exists() for f in ORT_WEB_FILES):
        print("onnxruntime-web: already in demo/vendor")
        return
    vendor.mkdir(parents=True, exist_ok=True)
    meta = json.load(urllib.request.urlopen(f"https://registry.npmjs.org/onnxruntime-web/{ORT_WEB_VERSION}", timeout=60))
    print(f"onnxruntime-web {ORT_WEB_VERSION}: downloading from registry.npmjs.org ...")
    blob = urllib.request.urlopen(meta["dist"]["tarball"], timeout=300).read()
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        wanted = {f"package/dist/{f}": f for f in ORT_WEB_FILES}
        for member in tar.getmembers():
            if member.name in wanted:
                (vendor / wanted[member.name]).write_bytes(tar.extractfile(member).read())
    missing = [f for f in ORT_WEB_FILES if not (vendor / f).exists()]
    if missing:
        sys.exit(f"onnxruntime-web files not found in the package: {missing}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-demo", action="store_true", help="skip the demo files and the browser runtime")
    a = ap.parse_args()
    step_model()
    T = step_label_text()
    if not a.no_demo:
        step_demo_assets(T)
        step_vendor()
    print("done. Next: python -m labeller.cli PHOTO --compare")


if __name__ == "__main__":
    main()
