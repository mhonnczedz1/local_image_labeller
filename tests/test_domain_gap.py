"""The domain gap test, on synthetic photos: quality scores, blind batches and the scoring maths."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from labeller.model_files import COMBINED, LAYERS, PICTURE_HALF
from pipeline.domain_gap import neutral_copy, photo_rows, sharpness, share, summarise

ROOT = Path(__file__).resolve().parent.parent


def noisy(w, h, seed):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))


def blocks(w, h, seed):
    """Random 16 by 12 colour blocks scaled up: the same scene at any size."""
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (12, 16, 3), dtype=np.uint8)).resize((w, h), Image.NEAREST)


def test_sharpness_drops_when_blurred_and_ignores_size():
    sharp = blocks(400, 300, 1)
    assert sharpness(sharp) > 3 * sharpness(sharp.filter(ImageFilter.GaussianBlur(12)))
    assert sharpness(blocks(800, 600, 1)) == pytest.approx(sharpness(blocks(400, 300, 1)), rel=0.35)


def test_neutral_copy_normalises_size_and_never_enlarges(tmp_path):
    for i, (w, h) in enumerate([(1000, 500), (300, 200), (500, 1000)]):
        src = tmp_path / f"s{i}.png"
        noisy(w, h, i).save(src)
        out = neutral_copy(src, tmp_path / f"d{i}.jpg")
        assert max(out.size) == min(360, max(w, h))
    assert (tmp_path / "d0.jpg").suffix == ".jpg"


def test_summarise_reports_gap_and_quality_bands():
    rng = np.random.default_rng(0)
    key, judged = {}, {}
    for i in range(80):
        name = "phone" if i % 2 else "public"
        p_ok = 0.4 if name == "phone" else 0.7
        labels = [f"l{i}_{j}" for j in range(5)]
        key[f"p{i:03d}"] = {"set": name, "sharp": float(rng.uniform(10, 500) * (0.6 if name == "phone" else 1.0)),
                            "bright": 100.0, "labels": labels, "cosine": [0.3] * 5}
        judged[f"p{i:03d}"] = {l for l in labels if rng.random() < p_ok}
    text = summarise(key, judged, ("phone", "public"))
    assert "Difference (phone minus public)" in text and "lowest third" in text
    rows = photo_rows(key, judged)
    assert share([r for r in rows if r["set"] == "public"]) > share([r for r in rows if r["set"] == "phone"])


@pytest.mark.skipif(not (COMBINED.exists() and PICTURE_HALF.exists()), reason="needs scripts/setup.py")
def test_make_writes_blind_batches_that_do_not_reveal_the_set(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    for i in range(6):
        noisy(360, 270, i).save(a / f"phoneish_{i}.jpg")
        noisy(540, 360, 10 + i).save(b / f"stocky_{i}.jpg")
    labels = tmp_path / "labels.txt"
    labels.write_text("\n".join(["cat", "dog", "sea", "tree", "car", "house", "flower", "night", "snow", "red"]) + "\n")
    work = tmp_path / "work"
    subprocess.run([sys.executable, "-m", "pipeline.domain_gap", "make", "--a", str(a), "--b", str(b), "--labels", str(labels),
                    "--work", str(work), "--n", "4"], check=True, cwd=ROOT, capture_output=True)
    batch = (work / "judge" / "batch-1.txt").read_text()
    assert "phoneish" not in batch and "stocky" not in batch and "phone" not in batch.replace("phoneish", "")
    key = json.loads((work / "key.json").read_text())
    assert len(key) == 8 and {k["set"] for k in key.values()} == {"phone", "public"}
    sizes = {Image.open(p).size[0] for p in (work / "photos").glob("*.jpg")}
    assert sizes <= {360, 270}  # both sets normalised to the same long side


def test_summarise_adds_subject_split_and_skip_counts():
    key = {f"p{i}": {"set": "phone" if i % 2 else "public", "sharp": float(i), "bright": 100.0,
                     "labels": ["a", "b", "c", "d", "e"], "cosine": [0.3] * 5} for i in range(40)}
    judged = {k: {"a"} for k in key}
    flags = {k: int(k[1:]) % 4 < 2 for k in key}
    stats = {"phone": {"kept": 20, "document_like_skipped": 7}, "public": {"kept": 20, "document_like_skipped": 1}}
    text = summarise(key, judged, ("phone", "public"), flags, stats)
    assert "people in the photo" in text and "no people" in text
    assert "phone 7 skipped for 20 kept" in text
