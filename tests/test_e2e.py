# tests/test_e2e.py
from pathlib import Path
import pytest

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.mark.slow
def test_register_then_recognize():
    from turtle_ai.detector import TurtleDetector
    from turtle_ai.embedder import CarapaceEmbedder
    from turtle_ai.pool import Pool
    from turtle_ai.registry import Registry
    from turtle_ai.pipeline import recognize

    dz = sorted((SAMPLES / "dazhuang").glob("*"))
    if len(dz) < 2:
        pytest.skip("need ≥2 dazhuang sample images")
    det, emb = TurtleDetector(), CarapaceEmbedder()
    with Pool(SAMPLES.parent / "data" / "e2e.sqlite") as p:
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
def test_discover_finds_two_species():
    from turtle_ai.detector import TurtleDetector
    from turtle_ai.embedder import CarapaceEmbedder
    from turtle_ai.pool import Pool
    from turtle_ai.pipeline import discover

    mixed = sorted((SAMPLES / "mixed").glob("*"))
    if len(mixed) < 6:
        pytest.skip("need ≥6 mixed sample images")
    det, emb = TurtleDetector(), CarapaceEmbedder()
    with Pool(SAMPLES.parent / "data" / "e2e.sqlite") as p:
        for img in mixed:
            for d in det.detect(img):
                p.append(emb.embed(d), ts=str(img), source=str(img), box=d.box)
        res = discover(p, out_dir=SAMPLES.parent / "data" / "discover",
                       min_obs=4, min_cluster_size=2)
        assert res is not None
        assert res.n_clusters >= 2
