# tests/test_matcher.py
import numpy as np
from turtle_ai.matcher import match, MatchResult


def _unit(v):
    return v / np.linalg.norm(v)


def test_match_returns_closest_named():
    named = {
        "A": np.stack([_unit(np.array([1.0, 0.0, 0.0]))]),
        "B": np.stack([_unit(np.array([0.0, 1.0, 0.0]))]),
    }
    r = match(_unit(np.array([0.95, 0.05, 0.0])), named, threshold=0.80)
    assert r.name == "A"
    assert r.score > 0.80


def test_match_below_threshold_is_unknown():
    named = {"A": np.stack([_unit(np.array([1.0, 0.0]))])}
    r = match(_unit(np.array([0.3, 0.95])), named, threshold=0.80)
    assert r.name is None
    assert r.score < 0.80


def test_match_empty_named_is_unknown():
    r = match(_unit(np.array([1.0, 0.0])), {}, threshold=0.80)
    assert r.name is None and r.score == 0.0


def test_best_of_uses_max_over_vectors():
    # turtle A has two vectors; query is identical to the second one
    named = {
        "A": np.stack([_unit(np.array([1.0, 0.0])), _unit(np.array([0.0, 1.0]))]),
    }
    r = match(_unit(np.array([0.0, 1.0])), named, threshold=0.80)
    assert r.name == "A" and r.score > 0.99
