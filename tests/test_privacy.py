"""AC-7: the repository holds no private data. Looks only at files git tracks."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()

IMAGE_OK = {p for p in tracked if p.startswith(("demo/samples/", "docs/images/"))}
FORBIDDEN_DIRS = ("data/", "runs/", "models/", "demo/vendor/", "demo/assets/")
PRIVATE_PATH = re.compile(r"/Users/")


def test_no_photos_models_or_run_folders_are_tracked():
    for p in tracked:
        if p == "demo/assets/.gitkeep":
            continue
        assert not p.startswith(FORBIDDEN_DIRS), f"{p} must not be tracked"
        if re.search(r"\.(jpe?g|png|webp|heic|gif|onnx|npy|npz|bin|safetensors)$", p, re.I):
            assert p in IMAGE_OK, f"{p} must not be tracked"


def test_only_the_shipped_layers_are_large():
    for p in tracked:
        size = (ROOT / p).stat().st_size
        assert size < 1_000_000, f"{p} is {size} bytes"
    assert (ROOT / "model" / "content_layers.json").exists()


def test_standalone_and_free_of_private_names():
    this = "tests/test_privacy.py"
    for p in tracked:
        if p == this or p.endswith((".jpg", ".json")):
            continue
        text = (ROOT / p).read_text(errors="ignore")
        assert not PRIVATE_PATH.search(text), f"{p} mentions a private path"
        assert "—" not in text and "–" not in text, f"{p} has an em or en dash"
