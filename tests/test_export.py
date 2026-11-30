"""train_layers output -> export_layers -> Tagger, on the synthetic world."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from labeller.tagger import Tagger
from tests.test_layers import make_world

ROOT = Path(__file__).resolve().parent.parent


def test_export_merges_skips_and_loads(tmp_path):
    X, Y = make_world(n=360)
    vec = tmp_path / "vec"
    vec.mkdir()
    np.save(vec / "vectors.npy", X.astype(np.float32))
    ids = [f"p{i}.jpg" for i in range(len(X))]
    (vec / "ids.txt").write_text("\n".join(ids) + "\n")
    names = ["scooter", "moped", "outdoor", "sea", "park", "receipt"]
    (tmp_path / "key.json").write_text(json.dumps({i: [names[j] for j in np.flatnonzero(Y[r])] for r, i in enumerate(ids)}))
    run = lambda *a: subprocess.run([sys.executable, "-m", *a], check=True, cwd=ROOT, capture_output=True, text=True)
    run("pipeline.train_layers", "--data", str(vec), str(tmp_path / "key.json"), "--out", str(tmp_path / "layers.json"))
    run("pipeline.export_layers", str(tmp_path / "layers.json"), str(tmp_path / "out"))
    asset = json.loads((tmp_path / "out" / "content_layers.json").read_text())
    assert "outdoor" not in asset["labels"]  # on the skip list
    assert "motorcycle" in asset["labels"] and "scooter" not in asset["labels"]  # merged
    assert asset["minLabels"] == 3 and asset["maxLabels"] == 5 and asset["floor"] == 0.3
    tags = Tagger(asset).tags(X[0])
    assert 0 < len(tags) <= 5


def test_shipped_layers_load_and_have_expected_shape():
    asset = json.loads((ROOT / "model" / "content_layers.json").read_text())
    t = Tagger(asset)
    assert len(asset["labels"]) == 229 and len(asset["members"]) == 305
    assert t.W.shape == (305, 512)
    x = np.random.default_rng(0).normal(size=512)
    x /= np.linalg.norm(x)
    assert len(t.tags(x)) <= 5
