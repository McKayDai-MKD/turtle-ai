# src/turtle_ai/cluster.py
"""HDBSCAN clustering + time-consistency split. Pure: numpy + sklearn only."""
from dataclasses import dataclass
import numpy as np
from sklearn.cluster import HDBSCAN


@dataclass
class ClusterResult:
    labels: np.ndarray   # int per observation; -1 = noise
    n_clusters: int


def _split_by_timestamp(labels: np.ndarray, timestamps: list) -> np.ndarray:
    """Two observations at the SAME timestamp cannot be the same individual
    (a turtle isn't in two places at once). Relabel duplicates to unique ids."""
    labels = labels.astype(int).copy()
    seen = set()
    nxt = -2                                    # -1 reserved for noise
    for i, (lab, ts) in enumerate(zip(labels, timestamps)):
        if lab < 0 or ts is None:
            continue
        key = (lab, ts)
        if key in seen:
            labels[i] = nxt
            nxt -= 1
        else:
            seen.add(key)
    return labels


def cluster(vectors: np.ndarray, timestamps: list, min_cluster_size: int) -> ClusterResult:
    X = np.asarray(vectors, dtype=np.float32)
    if len(X) < min_cluster_size:
        return ClusterResult(np.full(len(X), -1, dtype=int), 0)
    # vectors are L2-normalized -> euclidean is monotonic with cosine (avoids metric pitfalls)
    raw = HDBSCAN(min_cluster_size=min_cluster_size, allow_single_cluster=True).fit_predict(X)
    labels = _split_by_timestamp(raw, timestamps)
    unique = {int(x) for x in labels if x >= 0}
    return ClusterResult(labels, len(unique))
