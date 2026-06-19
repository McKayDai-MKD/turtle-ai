# src/turtle_ai/separability.py
"""识别可分性测量（纯函数，无 IO）。给定 gallery {name: matrix[N,D]}，统计自配自 vs 跨龟余弦分布。"""
import numpy as np

SELF_GAP_OK = 0.10       # 自-跨均值差 ≥ 此 → 不同龟易分（不同物种通常满足）
SIMILAR_GAP = 0.05       # ≥ 此 → 相似个体也勉强可分 → v1.1 微调可缓
# < SIMILAR_GAP → 相似个体分不开 → 触发 v1.1 度量学习


def _cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def measure_pairs(gallery: dict):
    """返回 (self_sims, cross_sims)：同龟向量两两余弦 / 不同龟向量两两余弦。"""
    names = list(gallery.keys())
    self_sims, cross_sims = [], []
    for i, ni in enumerate(names):
        vi = np.asarray(gallery[ni], dtype=np.float32)
        for a in range(len(vi)):
            for b in range(a + 1, len(vi)):
                self_sims.append(_cos(vi[a], vi[b]))
            for j in range(i + 1, len(names)):
                vj = np.asarray(gallery[names[j]], dtype=np.float32)
                for c in vj:
                    cross_sims.append(_cos(vi[a], c))
    return self_sims, cross_sims


def separability_summary(self_sims, cross_sims):
    sm = float(np.mean(self_sims)) if self_sims else 0.0
    cm = float(np.mean(cross_sims)) if cross_sims else 0.0
    gap = sm - cm
    if gap >= SELF_GAP_OK:
        verdict = "separable"
    elif gap >= SIMILAR_GAP:
        verdict = "marginal"
    else:
        verdict = "inseparable"
    return {
        "self_mean": sm, "cross_mean": cm, "gap": gap, "verdict": verdict,
        "self_min": float(min(self_sims)) if self_sims else 0.0,
        "cross_max": float(max(cross_sims)) if cross_sims else 0.0,
    }
