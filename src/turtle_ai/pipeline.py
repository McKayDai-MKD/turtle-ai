# src/turtle_ai/pipeline.py
"""Orchestration: recognize() and discover()."""
from dataclasses import dataclass
from datetime import datetime

from .matcher import match
from .config import MATCH_THRESHOLD, MATCH_THRESHOLD_ARC, MIN_DISCOVER_OBS, MIN_CLUSTER_SIZE


@dataclass
class Recognition:
    name: str | None
    score: float
    box: tuple
    conf: float


def _ts() -> str:
    return datetime.now().isoformat(timespec="seconds")


def recognize(image, detector, embedder, pool, threshold=MATCH_THRESHOLD,
               head=None, arc_threshold=MATCH_THRESHOLD_ARC):
    """检测→嵌入→匹配。head(ArcFace) 非空时，匹配前把 query 与 gallery 投影到判别空间；
    存储仍存 raw CLIP（head 是可重训的匹配期投影器）。"""
    named = pool.named_vectors()
    if head is not None:
        from .head import project
        import numpy as np
        named = {n: project(np.asarray(m), head) for n, m in named.items()}
        thr = arc_threshold
    else:
        thr = threshold
    recs = []
    for d in detector.detect(image):
        v = embedder.embed(d)                                  # raw CLIP 512（存原始）
        v_match = project(v, head) if head is not None else v
        r = match(v_match, named, thr)
        pool.append(v, ts=_ts(), source=_src(image), box=d.box, individual_name=r.name)
        recs.append(Recognition(r.name, r.score, d.box, d.conf))
    return recs


def _src(image) -> str | None:
    try:
        return str(image)
    except Exception:
        return None


def discover(pool, out_dir, min_obs=MIN_DISCOVER_OBS,
             min_cluster_size=MIN_CLUSTER_SIZE):
    """Cluster unnamed observations into individuals; save a contact sheet.
    Returns ClusterResult or None if too few observations. No models needed —
    operates on already-embedded observations already in the pool."""
    from .cluster import cluster
    from .annotate import contact_sheet
    from collections import defaultdict
    import numpy as np
    from PIL import Image
    import cv2

    mat, meta = pool.unnamed()
    if len(mat) < min_obs:
        return None
    res = cluster(mat, [m["ts"] for m in meta], min_cluster_size)
    pool.set_cluster_labels({meta[i]["id"]: int(res.labels[i]) for i in range(len(meta))})

    groups = defaultdict(list)
    for i, lab in enumerate(res.labels):
        if lab >= 0:
            groups[int(lab)].append(i)
    sheets = {}
    for lab, idxs in groups.items():
        sub = mat[idxs]
        centroid = sub.mean(axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-12)
        medoid = idxs[int(np.argmax(sub @ centroid))]
        m = meta[medoid]
        imgs = []
        if m["source"] and m["box"]:
            im = cv2.imread(m["source"])
            if im is not None:
                x1, y1, x2, y2 = m["box"]
                imgs.append(Image.fromarray(im[y1:y2, x1:x2][:, :, ::-1]))
        if not imgs:
            imgs.append(Image.new("RGB", (80, 80), (120, 120, 120)))
        sheets[lab] = imgs
    from pathlib import Path
    contact_sheet(sheets, Path(out_dir) / "discover.png")
    return res
