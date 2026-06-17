# tests/test_pipeline.py
import numpy as np
from turtle_ai.pool import Pool
from turtle_ai.registry import Registry
from turtle_ai.pipeline import recognize

from conftest import FakeDetector, FakeEmbedder


def test_recognize_names_registered_and_logs_observation(tmp_path):
    with Pool(tmp_path / "t.sqlite") as p:
        det, emb = FakeDetector(), FakeEmbedder()
        reg = Registry(p)
        reg.register("大壮", [emb.embed(det.detect("seed_a")[0])])
        recs = recognize("seed_a", det, emb, p, threshold=0.5)
        assert len(recs) == 1
        assert recs[0].name == "大壮"
        assert p.named_vectors()["大壮"].shape[0] == 2   # registered + logged


def test_recognize_unknown_when_below_threshold(tmp_path):
    with Pool(tmp_path / "t.sqlite") as p:
        det, emb = FakeDetector(), FakeEmbedder()
        reg = Registry(p)
        reg.register("大壮", [emb.embed(det.detect("seed_a")[0])])
        recs = recognize("seed_a", det, emb, p, threshold=1.5)  # impossible threshold
        assert all(r.name is None for r in recs)
        mat, _ = p.unnamed()
        assert mat.shape[0] == 1                              # logged unnamed
