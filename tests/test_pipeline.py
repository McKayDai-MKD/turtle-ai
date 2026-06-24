# tests/test_pipeline.py
import numpy as np
from turtle_ai.pool import Pool
from turtle_ai.registry import Registry
from turtle_ai.pipeline import recognize

from conftest import FakeDetector, FakeEmbedder, FakeLocalizer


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


def test_recognize_uses_sift_when_localizer_present(tmp_path):
    """CLIP 阈值设到不可能(1.5)仍认出 → 只能是 SIFT 命中（证明走了 SIFT 而非 CLIP）。"""
    with Pool(tmp_path / "t.sqlite") as p:
        det, emb, loc = FakeDetector(), FakeEmbedder(), FakeLocalizer()
        reg = Registry(p)
        d = det.detect("seed_a")[0]
        reg.register("大壮", [emb.embed(d)], sifts=[loc.extract(d)])
        assert "大壮" in p.named_sift()                        # sift 描述子入库
        recs = recognize("seed_a", det, emb, p, threshold=1.5, localizer=loc)
        assert recs[0].name == "大壮"


def test_recognize_sift_falls_back_to_clip(tmp_path):
    """SIFT 阈值设到不可能 → 回退 CLIP → 仍认出（验证逐检测回退）。"""
    with Pool(tmp_path / "t.sqlite") as p:
        det, emb, loc = FakeDetector(), FakeEmbedder(), FakeLocalizer()
        reg = Registry(p)
        d = det.detect("seed_a")[0]
        reg.register("大壮", [emb.embed(d)], sifts=[loc.extract(d)])
        recs = recognize("seed_a", det, emb, p, threshold=0.5,
                         localizer=loc, sift_min_inliers=10**9)
        assert recs[0].name == "大壮"                          # SIFT 不中 → CLIP 兜底


# --- discover ---
import numpy as np
from turtle_ai.pipeline import discover


def test_discover_clusters_observations_with_fakes(tmp_path):
    from conftest import FakeDetector, FakeEmbedder
    from turtle_ai.pool import Pool

    with Pool(tmp_path / "t.sqlite") as p:
        det, emb = FakeDetector(), FakeEmbedder()
        # ingest 8 frames of "seed_a", 8 of "seed_b" (two distinct fake axes)
        for s in ["seed_a"] * 8 + ["seed_b"] * 8:
            d = det.detect(s)[0]
            v = emb.embed(d)
            p.append(v, ts=s + str(np.random.rand()), source=s, box=d.box)
        res = discover(p, out_dir=tmp_path / "out",
                       min_obs=4, min_cluster_size=3)
        assert res is not None
        assert res.n_clusters == 2
        clusters = p.list_clusters()
        assert len(clusters) == 2
        # contact sheet written
        assert (tmp_path / "out" / "discover.png").exists()
