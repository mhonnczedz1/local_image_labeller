"""The browser code against the Python code: same resize (to the byte), same labels from the same vector.

Needs Node, scripts/setup.py (model, demo assets, browser runtime). Skipped otherwise.
"""
import base64
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from labeller.clip import PictureEncoder, SIZE, open_rgb, prepare
from labeller.model_files import LABEL_TEXT, LAYERS, PICTURE_HALF
from labeller.tagger import Tagger
from labeller.zero_shot import zero_shot_labels

ROOT = Path(__file__).resolve().parent.parent
READY = PICTURE_HALF.exists() and (ROOT / "demo/vendor/ort.wasm.min.js").exists() and (ROOT / "demo/assets/label_text.bin").exists()
pytestmark = pytest.mark.skipif(not (READY and shutil.which("node")), reason="needs node and scripts/setup.py")


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def synthetic(w: int, h: int, seed: int) -> np.ndarray:
    """A smooth, colourful picture with edges: gradients, a few blocks and some noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([(xx / w) * 255, (yy / h) * 255, ((xx + yy) / (w + h)) * 255], axis=-1)
    for _ in range(6):
        x0, y0 = rng.integers(0, w // 2), rng.integers(0, h // 2)
        img[y0 : y0 + h // 3, x0 : x0 + w // 3] = rng.integers(0, 255, 3)
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_browser_code_matches_python(tmp_path):
    encoder, tagger = PictureEncoder(), Tagger.load(LAYERS)
    text = np.load(LABEL_TEXT).astype(np.float32)
    labels = json.loads(LAYERS.read_text())["labels"]
    images = []
    cases = [("synthetic", Image.fromarray(synthetic(w, h, n))) for n, (w, h) in enumerate(
        [(640, 480), (300, 700), (224, 300), (180, 120), (1000, 640), (381, 591), (653, 957)]  # shrink, tall (both pass orders), one exact axis, enlarge
    )]
    cases += [("photo", open_rgb(p)) for p in sorted((ROOT / "demo" / "samples").glob("*.jpg"))]
    for kind, im in cases:
        rgb = np.asarray(im)
        w, h = im.size
        resized = np.asarray(im.resize((SIZE, SIZE), Image.BICUBIC), dtype=np.uint8)
        x = encoder.images([im])[0]
        images.append({
            "kind": kind, "w": w, "h": h, "rgb": b64(rgb), "resized": b64(resized),
            "tensor": b64(prepare(im).astype("<f4")), "vector": b64(x.astype("<f4")),
            "tags": tagger.tags(x.astype(np.float64)),
            "base": [l for l, _ in zero_shot_labels(x, text, labels)],
        })
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"root": str(ROOT), "images": images}))
    r = subprocess.run(["node", str(ROOT / "tests/js/parity.mjs"), str(spec)], capture_output=True, text=True, cwd=ROOT, timeout=600)
    print(r.stdout, r.stderr)
    assert r.returncode == 0, r.stdout + r.stderr
