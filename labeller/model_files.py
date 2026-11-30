"""Where the base model comes from and how to fetch it.

The base model is TinyCLIP ViT-39M/16 with a 19M text tower (YFCC15M), MIT licensed by its authors
(https://huggingface.co/wkcn/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M). The ONNX export used here is the public
community conversion below, one file that holds both the picture half and the text half, int8 quantized.
It is never committed to this repository.
"""

from __future__ import annotations

from pathlib import Path

REPO_ID = "onnx-community/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M-ONNX"
FILES = ["onnx/model_int8.onnx", "tokenizer.json", "preprocessor_config.json"]

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models" / "tinyclip39m"
COMBINED = MODELS_DIR / "onnx" / "model_int8.onnx"
PICTURE_HALF = MODELS_DIR / "clip_vision_int8.onnx"  # cut out of the combined file by scripts/setup.py
LABEL_TEXT = MODELS_DIR / "label_text.npy"  # text vectors of the shipped labels, for the base column
LAYERS = ROOT / "model" / "content_layers.json"


def fetch(dest: Path = MODELS_DIR) -> Path:
    """Download the combined int8 model, tokenizer and preprocessing config. Safe to re-run."""
    from huggingface_hub import hf_hub_download

    for name in FILES:
        hf_hub_download(REPO_ID, name, local_dir=str(dest))
    return dest / "onnx" / "model_int8.onnx"
