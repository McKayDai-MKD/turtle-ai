# tests/test_cluster.py
import numpy as np
from turtle_ai.cluster import cluster


def _unit(v):
    return v / np.linalg.norm(v)


def test_two_obvious_blobs_two_clusters():
    a = np.stack([_unit(np.array([1.0, 0.0]))] * 6)
    b = np.stack([_unit(np.array([0.0, 1.0]))] * 6)
    X = np.vstack([a, b])
    ts = [f"t{i}" for i in range(12)]          # all distinct timestamps
    res = cluster(X, ts, min_cluster_size=3)
    assert res.n_clusters == 2
    # first 6 same label, next 6 same (different) label, none noise
    assert len(set(res.labels[:6].tolist())) == 1
    assert len(set(res.labels[6:].tolist())) == 1
    assert res.labels[0] != res.labels[6]


def test_far_point_is_noise():
    a = np.stack([_unit(np.array([1.0, 0.0]))] * 6)
    far = np.stack([_unit(np.array([-1.0, -1.0]))])   # 1 lone point
    X = np.vstack([a, far])
    ts = [f"t{i}" for i in range(7)]
    res = cluster(X, ts, min_cluster_size=3)
    assert res.labels[-1] == -1


def test_same_timestamp_same_cluster_gets_split():
    # two identical vectors, but SAME timestamp -> cannot be one turtle
    X = np.stack([_unit(np.array([1.0, 0.0]))] * 6)
    ts = ["t0"] * 6
    res = cluster(X, ts, min_cluster_size=3)
    # only one true cluster survives, the duplicates are split off
    assert res.labels[0] >= 0
    assert len(set(res.labels.tolist())) > 1


def test_too_few_observations_all_noise():
    X = np.stack([_unit(np.array([1.0, 0.0]))] * 2)
    res = cluster(X, ["t0", "t1"], min_cluster_size=3)
    assert res.n_clusters == 0
    assert (res.labels == -1).all()
