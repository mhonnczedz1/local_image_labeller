"""Needs the base model (python scripts/setup.py). Skipped when it has not been downloaded."""
import numpy as np
import pytest
from PIL import Image

from labeller.model_files import COMBINED

pytestmark = pytest.mark.skipif(not COMBINED.exists(), reason="base model not downloaded")


@pytest.fixture(scope="module")
def clip():
    from labeller.clip import TinyClip

    return TinyClip()


def test_picture_vector_is_unit_length_and_repeatable(clip):
    img = Image.new("RGB", (320, 240), (200, 30, 30))
    a, b = clip.images([img]), clip.images([img])
    assert a.shape == (1, 512)
    assert abs(np.linalg.norm(a[0]) - 1) < 1e-5
    assert np.array_equal(a, b)


def test_text_matches_its_own_concept_better_than_another(clip):
    red = Image.new("RGB", (224, 224), (220, 20, 20))
    x = clip.images([red])[0]
    t = clip.label_vectors(["red", "blue"])
    assert float(t[0] @ x) > float(t[1] @ x)
