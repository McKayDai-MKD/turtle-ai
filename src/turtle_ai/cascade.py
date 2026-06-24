# src/turtle_ai/cascade.py
"""CLIP-first → top-K SIFT 级联（B2B API 快路径）。纯 + 可注入，便于单测。

决策（scripts/cascade_spike.py 验证 τ=.30/δ=.05 → 89.5% 精度、SIFT 触发 5%、822ms/q）：
按 CLIP/ArcFace 排龟 → top1≥τ 且 margin(top1-top2)≥δ → 直接返回 CLIP（跳过 SIFT）；
否则 SIFT 只比 top-K 候选龟——把【过滤后的 gallery dict】传给现有 match_sift，而非全 gallery
（核心提速，零新匹配器代码）→ 返回 SIFT 或 unknown。
"""
from dataclasses import dataclass

import numpy as np

from .config import (CASCADE_TAU, CASCADE_DELTA, CASCADE_TOPK, CASCADE_TAU_RAW,
                     CASCADE_LOWCONF, SIFT_MIN_INLIERS)
from .matcher import MatchResult
from .sift import match_sift


@dataclass
class CascadeResult:
    name: str | None
    score: float            # CLIP 路径=余弦；SIFT 路径=内点数
    box: tuple
    conf: float
    path: str               # "clip" | "sift" | "unknown"
    sift_triggered: bool
    margin: float = 0.0     # CLIP top1-top2 余弦差（borderline → low_confidence 信号）

    @property
    def low_confidence(self) -> bool:
        """clip 路径且 margin 偏小 → 答案未 SIFT 验证、且 CLIP 险胜，建议客户端 accurate 复核。"""
        return self.path == "clip" and self.margin < CASCADE_LOWCONF


def rank_clip(named, q_vec, head=None):
    """named:{name: matrix[N,512] raw CLIP}。按最佳向量余弦降序返回 [(name, score)]。
    head 在则双方投影到 ArcFace 空间（对齐 pipeline.recognize / cascade_spike）。纯 numpy。"""
    if not named:
        return []
    if head is not None:
        from .head import project
        named = {n: project(np.asarray(m), head) for n, m in named.items()}
        q = project(np.asarray(q_vec, dtype=np.float32), head)
    else:
        q = np.asarray(q_vec, dtype=np.float32)
    qn = np.linalg.norm(q) + 1e-12
    ranked = []
    for name, mat in named.items():
        mat = np.asarray(mat, dtype=np.float32)
        sims = (mat @ q) / (np.linalg.norm(mat, axis=1) * qn + 1e-12)
        ranked.append((name, float(sims.max())))
    return sorted(ranked, key=lambda x: -x[1])


def cascade_recognize(detection, embedder, sift_extractor, named_vectors, named_sift,
                      head=None, tau=None, delta=CASCADE_DELTA, topk=CASCADE_TOPK,
                      min_inliers=SIFT_MIN_INLIERS) -> CascadeResult:
    """单检测的级联认龟。tau=None 时按 head 自适应（ArcFace 空间=CASCADE_TAU；raw CLIP 冷启动=CASCADE_TAU_RAW）。"""
    box, conf = detection.box, detection.conf
    v = embedder.embed(detection)                         # raw CLIP 512
    ranked = rank_clip(named_vectors, v, head=head)
    if not ranked:
        return CascadeResult(None, 0.0, box, conf, "unknown", False)
    (n1, s1) = ranked[0]
    _, s2 = (ranked[1] if len(ranked) > 1 else ("", -1.0))
    margin = s1 - s2
    eff_tau = tau if tau is not None else (CASCADE_TAU_RAW if head is None else CASCADE_TAU)
    if s1 >= eff_tau and margin >= delta:                 # CLIP 自信 → 直接返回
        return CascadeResult(n1, s1, box, conf, "clip", False, margin)
    # 模糊 → SIFT 只比 top-K 候选（核心优化：过滤 gallery dict）
    topk_names = [n for n, _ in ranked[:topk]]
    filtered = {n: named_sift[n] for n in topk_names if n in named_sift}
    if not filtered:
        return CascadeResult(None, s1, box, conf, "unknown", False, margin)
    pts, des = sift_extractor.extract(detection)
    if pts is None:
        return CascadeResult(None, s1, box, conf, "unknown", False, margin)
    rs = match_sift(pts, des, filtered, min_inliers)
    path = "sift" if rs.name is not None else "unknown"
    return CascadeResult(rs.name, rs.score, box, conf, path, True, margin)
