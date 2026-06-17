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
