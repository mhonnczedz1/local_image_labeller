"""Chapter 3: embed a folder of photos into picture vectors, once.

Every later script works on these vectors, not on photos, so the model runs once per photo.

Usage:
  python -m pipeline.embed_photos PHOTO_DIR OUT_DIR
Writes OUT_DIR/vectors.npy (n by 512, float32, L2 normalised) and OUT_DIR/ids.txt (one photo path per line,
relative to PHOTO_DIR, in the same order). Photos stay where they are; nothing is copied or uploaded.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from labeller.clip import TinyClip

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}


def main() -> None:
    photo_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    paths = sorted(p for p in photo_dir.rglob("*") if p.suffix.lower() in EXTS and not p.name.startswith("."))
    if not paths:
        sys.exit(f"No photos found under {photo_dir}")
    model = TinyClip()
    vectors = model.images(paths)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "vectors.npy", vectors.astype(np.float32))
    (out_dir / "ids.txt").write_text("\n".join(p.relative_to(photo_dir).as_posix() for p in paths) + "\n")
    print(f"{len(paths)} photos -> {out_dir / 'vectors.npy'}")


if __name__ == "__main__":
    main()
