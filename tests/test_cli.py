"""The CLI end to end on a generated picture. Needs scripts/setup.py --no-demo; skipped otherwise."""
import json

import pytest
from PIL import Image

from labeller.model_files import LABEL_TEXT, LAYERS, PICTURE_HALF

pytestmark = pytest.mark.skipif(not (PICTURE_HALF.exists() and LABEL_TEXT.exists()), reason="run scripts/setup.py first")


def test_cli_json_compare(tmp_path, capsys):
    from labeller.cli import main

    photo = tmp_path / "sky.png"
    Image.new("RGB", (300, 200), (90, 140, 230)).save(photo)
    assert main([str(photo), "--compare", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out) == 1
    labels = set(json.loads(LAYERS.read_text())["labels"])
    assert 1 <= len(out[0]["with_layers"]) <= 5
    assert len(out[0]["base"]) in range(3, 6)
    assert all(t["label"] in labels for t in out[0]["with_layers"] + out[0]["base"])


def test_cli_explains_missing_setup(tmp_path, monkeypatch, capsys):
    from labeller import cli

    monkeypatch.setattr(cli, "PICTURE_HALF", tmp_path / "nope.onnx")
    assert cli.main(["x.jpg"]) == 2
    assert "scripts/setup.py" in capsys.readouterr().err
