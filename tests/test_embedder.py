# tests/test_embedder.py
import numpy as np
import pytest
from turtle_ai.embedder import CarapaceEmbedder


@pytest.mark.slow
def test_embed_shape_and_normalized():
    emb = CarapaceEmbedder()
    crop = np.zeros((224, 224, 3), dtype=np.uint8)
    v = emb.embed(crop)
    assert v.shape == (512,)
    assert abs(np.linalg.norm(v) - 1.0) < 1e-4


@pytest.mark.slow
def test_embed_deterministic():
    emb = CarapaceEmbedder()
    crop = (np.ones((64, 64, 3), dtype=np.uint8) * 123)
    assert np.allclose(emb.embed(crop), emb.embed(crop))
