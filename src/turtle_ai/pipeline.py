# src/turtle_ai/pipeline.py
"""Orchestration: recognize() and discover()."""
from dataclasses import dataclass
from datetime import datetime

from .matcher import match
from .config import MATCH_THRESHOLD, MIN_DISCOVER_OBS, MIN_CLUSTER_SIZE


@dataclass
class Recognition:
    name: str | None
    score: float
    box: tuple
    conf: float


def _ts() -> str:
    return datetime.now().isoformat(timespec="seconds")


def recognize(image, detector, embedder, pool, threshold=MATCH_THRESHOLD):
    named = pool.named_vectors()
    recs = []
    for d in detector.detect(image):
        v = embedder.embed(d)
        r = match(v, named, threshold)
        pool.append(v, ts=_ts(), source=_src(image), box=d.box, individual_name=r.name)
        recs.append(Recognition(r.name, r.score, d.box, d.conf))
    return recs


def _src(image) -> str | None:
    try:
        return str(image)
    except Exception:
        return None
