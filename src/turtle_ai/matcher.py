# src/turtle_ai/matcher.py
"""Cosine best-of matching. Pure: numpy only, no IO."""
from dataclasses import dataclass
import numpy as np


@dataclass
class MatchResult:
    name: str | None
    score: float


def match(query: np.ndarray, named: dict[str, np.ndarray], threshold: float) -> MatchResult:
    """`named`: {name: matrix[N, D]}. Pick the turtle whose best vector cosine
    to `query` is highest; return its name if >= threshold else None."""
    if not named:
        return MatchResult(None, 0.0)
    q = np.asarray(query, dtype=np.float32)
    qn = np.linalg.norm(q) + 1e-12
    best_name, best_score = None, 0.0
    for name, mat in named.items():
        mat = np.asarray(mat, dtype=np.float32)
        sims = (mat @ q) / (np.linalg.norm(mat, axis=1) * qn + 1e-12)
        top = float(sims.max())
        if top > best_score:
            best_name, best_score = name, top
    if best_score >= threshold:
        return MatchResult(best_name, best_score)
    return MatchResult(None, best_score)


def match_with_margin(query, named, threshold, min_margin=0.0):
    """开集拒识：返回 top1 名+分，且 top1-top2 margin < min_margin 时拒识（name=None）。

    原理：margin 小 = 模型在 top1/top2 间犹豫 = 信息不足（部分露出）或不匹配（非库龟）
    → 标 unknown，不硬塞 ID。margin 大 = 有决定性证据 → 认。不依赖龟大小，不误剔小龟。
    返回 (MatchResult, margin, top2_score)。
    """
    if not named:
        return MatchResult(None, 0.0), 0.0, 0.0
    q = np.asarray(query, dtype=np.float32)
    qn = np.linalg.norm(q) + 1e-12
    # 每只龟的最高余弦
    per = []
    for name, mat in named.items():
        mat = np.asarray(mat, dtype=np.float32)
        sims = (mat @ q) / (np.linalg.norm(mat, axis=1) * qn + 1e-12)
        per.append((name, float(sims.max())))
    per.sort(key=lambda x: -x[1])
    n1, s1 = per[0]
    s2 = per[1][1] if len(per) > 1 else -1.0
    margin = s1 - s2
    # 拒识条件：top1 不过阈值 OR margin 不足
    if s1 < threshold or margin < min_margin:
        return MatchResult(None, s1), margin, s2
    return MatchResult(n1, s1), margin, s2
