"""TinyCLIP 39M through ONNX Runtime: picture vectors and text vectors.

The ONNX file holds both halves, so every call feeds a dummy input to the half it does not use.
Picture preparation is deliberately simple and is the same everywhere (Python, and the browser demo):
squash the whole photo to 224 by 224 with bicubic resampling (no crop), scale to 0 to 1, subtract the CLIP
mean and divide by the CLIP standard deviation. Vectors are L2 normalised, so a dot product is a cosine.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps

from .model_files import COMBINED, MODELS_DIR, PICTURE_HALF

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
SIZE = 224


def l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def open_rgb(src: str | Path | Image.Image) -> Image.Image:
    img = src if isinstance(src, Image.Image) else Image.open(src)
    return ImageOps.exif_transpose(img).convert("RGB")


def prepare(src: str | Path | Image.Image) -> np.ndarray:
    """One photo to the model's input: shape (1, 3, 224, 224), float32."""
    a = np.asarray(open_rgb(src).resize((SIZE, SIZE), Image.BICUBIC), dtype=np.float32) / 255.0
    a = (a - MEAN) / STD
    return a.transpose(2, 0, 1)[None].astype(np.float32)


class TinyClip:
    def __init__(self, model: Path = COMBINED, models_dir: Path = MODELS_DIR) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(models_dir / "tokenizer.json"))
        eot = self.tok.token_to_id("<|endoftext|>")
        self.tok.enable_padding(length=77, pad_id=eot, pad_token="<|endoftext|>")
        self.tok.enable_truncation(77)
        cfg = json.loads((models_dir / "preprocessor_config.json").read_text())
        assert np.allclose(cfg["image_mean"], MEAN) and np.allclose(cfg["image_std"], STD)

    def images(self, srcs: Iterable[str | Path | Image.Image]) -> np.ndarray:
        """Picture vectors, shape (n, 512), L2 normalised."""
        dummy = np.ones((1, 77), dtype=np.int64)
        out = [
            self.sess.run(["image_embeds"], {"input_ids": dummy, "attention_mask": dummy, "pixel_values": prepare(s)})[0][0]
            for s in srcs
        ]
        return l2(np.stack(out))

    def texts(self, prompts: list[str], batch: int = 128) -> np.ndarray:
        """Text vectors, shape (n, 512), L2 normalised.

        The file is dynamically quantised to int8, so activation scales are computed per batch: a prompt's
        vector shifts slightly with the other prompts in its batch (cosine above 0.99 across batchings).
        Picture vectors are computed one photo at a time and are exactly reproducible.
        """
        zeros = np.zeros((1, 3, SIZE, SIZE), np.float32)
        chunks = []
        for i in range(0, len(prompts), batch):
            enc = self.tok.encode_batch(prompts[i : i + batch])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            chunks.append(self.sess.run(["text_embeds"], {"input_ids": ids, "attention_mask": mask, "pixel_values": zeros})[0])
        return l2(np.concatenate(chunks))

    def label_vectors(self, labels: list[str]) -> np.ndarray:
        """Text vectors for labels, using the prompt the whole project used: "a photo of X"."""
        return self.texts([f"a photo of {l}" for l in labels])


class PictureEncoder:
    """The picture half only (about 40 MB, made by scripts/setup.py). Same vectors as TinyClip.images, no text half."""

    def __init__(self, model: Path = PICTURE_HALF) -> None:
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])

    def images(self, srcs: Iterable[str | Path | Image.Image]) -> np.ndarray:
        out = [self.sess.run(["image_embeds"], {"pixel_values": prepare(s)})[0][0] for s in srcs]
        return l2(np.stack(out))
