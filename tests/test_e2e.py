# tests/test_e2e.py
from pathlib import Path
import pytest

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.mark.slow
def test_register_then_recognize(tmp_path):
    from turtle_ai.detector import TurtleDetector
    from turtle_ai.embedder import CarapaceEmbedder
    from turtle_ai.pool import Pool
    from turtle_ai.registry import Registry
    from turtle_ai.pipeline import recognize

    dz = sorted((SAMPLES / "dazhuang").glob("*"))
    if len(dz) < 2:
        pytest.skip("need ≥2 dazhuang sample images")
    det, emb = TurtleDetector(), CarapaceEmbedder()
    with Pool(tmp_path / "e2e.sqlite") as p:
        reg = Registry(p)
        vecs = []
        for img in dz:
            ds = det.detect(img)
            if ds:
                vecs.append(emb.embed(max(ds, key=lambda x: x.conf)))
        if not vecs:
            pytest.skip("detector found no turtle in samples")
        reg.register("大壮", vecs, replace=True)
        recs = recognize(dz[0], det, emb, p)
        assert any(r.name == "大壮" for r in recs)


@pytest.mark.slow
def test_discover_does_not_split_clip_inseparable_species(tmp_path):
    """samples/mixed 是两种龟(中华草龟/巴西龟)，但 CLIP 全局嵌入分不开它们——实测
    between-species 余弦 0.856 > within 0.837(gap 为负)，HDBSCAN 任意 min_cluster_size
    都合成 1 簇。这是全局 CLIP 对相似龟的已知局限(与认龟同源问题)。discover 应诚实，
    不把这俩硬拆成 2 簇。（discover 机制本身由 test_pipeline 的 fake 用例覆盖。）"""
    from turtle_ai.detector import TurtleDetector
    from turtle_ai.embedder import CarapaceEmbedder
    from turtle_ai.pool import Pool
    from turtle_ai.pipeline import discover

    mixed = sorted((SAMPLES / "mixed").glob("*"))
    if len(mixed) < 6:
        pytest.skip("need ≥6 mixed sample images")
    det, emb = TurtleDetector(), CarapaceEmbedder()
    with Pool(tmp_path / "e2e.sqlite") as p:
        for img in mixed:
            for d in det.detect(img):
                p.append(emb.embed(d), ts=str(img), source=str(img), box=d.box)
        res = discover(p, out_dir=tmp_path / "discover",
                       min_obs=4, min_cluster_size=2)
        assert res is not None
        assert res.n_clusters < 2                       # CLIP 分不开 → 不硬拆
