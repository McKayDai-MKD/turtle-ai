# tests/test_cascade.py
"""级联决策逻辑单元测：用可控 stub 精确触发 clip/sift/unknown 三分支，
并 spy match_sift 验证 top-K 过滤（核心优化）。不依赖真模型。"""
import numpy as np
import pytest

from turtle_ai import cascade as cas
from turtle_ai.cascade import rank_clip, cascade_recognize, CascadeResult
from turtle_ai.matcher import MatchResult


class StubDet:
    box = (0, 0, 4, 4); conf = 0.9


class StubEmbedder:
    def __init__(self, v): self.v = np.asarray(v, dtype=np.float32)
    def embed(self, detection): return self.v


class StubSift:
    def __init__(self, feat): self.feat = feat       # (pts,des) 或 None
    def extract(self, detection): return self.feat


def _u(v):
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-12)


def _named(*vecs):
    return {f"t{i}": np.stack([_u(v)]) for i, v in enumerate(vecs)}


def test_rank_clip_descending():
    named = _named([1, 0, 0], [0, 1, 0])
    r = rank_clip(named, _u([1, 0, 0]))
    assert r[0][0] == "t0" and abs(r[0][1] - 1.0) < 1e-5
    assert r[1][0] == "t1"


def test_confident_clip_path_skips_sift():
    # query 与 t0 完全同向、与 t1 正交 → margin=1，top1=1.0 ≥ raw-tau(0.80)
    named = _named([1, 0, 0], [0, 1, 0])
    sift = StubSift(None)                                  # 若误走 SIFT 会炸（extract 不该被调）
    res = cascade_recognize(StubDet(), StubEmbedder(_u([1, 0, 0])), sift, named, {})
    assert res.path == "clip" and res.name == "t0" and res.sift_triggered is False


def test_borderline_clip_is_low_confidence():
    # query 与 t0 同向、但 t1 余弦 0.9（margin 0.1，≥δ 走 clip 但 <CASCADE_LOWCONF）
    named = _named([1, 0], [0.9, 0.436])
    res = cascade_recognize(StubDet(), StubEmbedder(_u([1, 0])), StubSift(None), named, {})
    assert res.path == "clip"
    assert res.margin == pytest.approx(0.10, abs=0.02)
    assert res.low_confidence is True                     # 险胜 → 建议客户端 accurate 复核


def test_high_margin_clip_not_low_confidence():
    named = _named([1, 0, 0], [0, 1, 0])
    res = cascade_recognize(StubDet(), StubEmbedder(_u([1, 0, 0])), StubSift(None), named, {})
    assert res.path == "clip" and res.low_confidence is False


def test_ambiguous_triggers_sift_topk_filtered(monkeypatch):
    # 5 只龟；query=[1,1,1] → t3/t4 并列最高(0.816)、margin 0 → 不自信 → 走 SIFT
    named = _named([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1])
    sift_feat = (np.zeros((3, 2), np.float32), np.zeros((3, 128), np.float32))
    captured = {}

    def fake_match(qp, qd, gallery, min_inliers):
        captured["keys"] = list(gallery.keys())
        return MatchResult("t0", 30.0)

    monkeypatch.setattr(cas, "match_sift", fake_match)
    res = cascade_recognize(StubDet(), StubEmbedder(_u([1, 1, 1])), StubSift(sift_feat),
                            named, {f"t{i}": [sift_feat] for i in range(5)}, head=None)
    assert res.path == "sift" and res.name == "t0" and res.sift_triggered is True
    assert len(captured["keys"]) == cas.CASCADE_TOPK          # ← 只比 top-K，非全 5 只


def test_sift_below_threshold_is_unknown(monkeypatch):
    named = _named([1, 0, 0], [0, 1, 0])
    sift_feat = (np.zeros((3, 2), np.float32), np.zeros((3, 128), np.float32))
    monkeypatch.setattr(cas, "match_sift",
                        lambda qp, qd, g, m: MatchResult(None, 3.0))   # 内点 3 < 12
    res = cascade_recognize(StubDet(), StubEmbedder(_u([1, 1, 0])), StubSift(sift_feat),
                            named, {"t0": [sift_feat], "t1": [sift_feat]}, head=None)
    assert res.path == "unknown" and res.name is None and res.sift_triggered is True


def test_no_sift_descriptors_unknown():
    named = _named([1, 0, 0], [0, 1, 0])
    # 有 CLIP gallery 但 named_sift 空（龟注册时没抽到 sift）→ 模糊也回 unknown
    res = cascade_recognize(StubDet(), StubEmbedder(_u([1, 1, 0])), StubSift(None),
                            named, {}, head=None)
    assert res.path == "unknown" and res.name is None


def test_empty_gallery_unknown():
    res = cascade_recognize(StubDet(), StubEmbedder(_u([1, 0, 0])), StubSift(None), {}, {})
    assert res.path == "unknown" and res.name is None
