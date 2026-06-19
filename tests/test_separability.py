# tests/test_separability.py
import numpy as np
from turtle_ai.separability import measure_pairs, separability_summary


def _v(x):
    v = np.array(x, dtype=np.float32); return v / (np.linalg.norm(v) + 1e-12)


def test_measure_pairs_self_high_cross_low():
    # 3 只龟，每只 2 向量
    gallery = {
        "大壮": np.stack([_v([1, 0, 0]), _v([0.99, 0.01, 0])]),
        "小青": np.stack([_v([0, 1, 0]), _v([0, 0.99, 0.01])]),
        "阿花": np.stack([_v([0, 0, 1]), _v([0.01, 0, 0.99])]),
    }
    self_sims, cross_sims = measure_pairs(gallery)
    assert min(self_sims) > max(cross_sims)     # 自配自 远高于 跨龟
    assert all(s > 0.99 for s in self_sims)


def test_separability_summary_returns_decision():
    summary = separability_summary(self_sims=[0.99, 0.98], cross_sims=[0.1, 0.05])
    assert summary["self_mean"] > summary["cross_mean"]
    assert summary["gap"] > 0
    assert summary["verdict"] in ("separable", "marginal", "inseparable")
