# src/turtle_ai/pipeline.py
"""Orchestration: recognize() and discover()."""
from dataclasses import dataclass
from datetime import datetime

from .matcher import match
from .sift import match_sift
from .config import (MATCH_THRESHOLD, MATCH_THRESHOLD_ARC, MIN_DISCOVER_OBS,
                     MIN_CLUSTER_SIZE, SIFT_MIN_INLIERS)


@dataclass
class Recognition:
    name: str | None
    score: float
    box: tuple
    conf: float


def _ts() -> str:
    return datetime.now().isoformat(timespec="seconds")


def recognize(image, detector, embedder, pool, threshold=MATCH_THRESHOLD,
               head=None, arc_threshold=MATCH_THRESHOLD_ARC,
               localizer=None, sift_min_inliers=SIFT_MIN_INLIERS, log=True):
    """检测→匹配。localizer(SIFT) 在场且该龟有 sift 描述子时，优先全分辨率纹理匹配；
    SIFT 不达阈值则逐检测回退 CLIP(+head) cosine。存储始终存 raw CLIP；localizer 在场时
    一并存 sift 描述子（抽取已付成本，留作未来 SIFT discover）。返回 list[Recognition]，
    形状不变 → annotate.draw 直接可用。log=False 时只匹配不入库（API 无状态查询用）。"""
    named = pool.named_vectors()
    if head is not None:
        from .head import project
        import numpy as np
        named = {n: project(np.asarray(m), head) for n, m in named.items()}
        thr = arc_threshold
    else:
        thr = threshold
    sift_gallery = pool.named_sift() if localizer is not None else None
    recs = []
    for d in detector.detect(image):
        v = embedder.embed(d)                                  # raw CLIP（存原始 + CLIP 回退）
        v_match = project(v, head) if head is not None else v
        r = match(v_match, named, thr)                         # CLIP 结果（基线 / 回退）
        pts, des = None, None
        if localizer is not None and sift_gallery:
            pts, des = localizer.extract(d)
            if pts is not None:
                rs = match_sift(pts, des, sift_gallery, sift_min_inliers)
                if rs.name is not None:
                    r = rs                                     # SIFT 命中 → 采用
        if log:
            pool.append(v, ts=_ts(), source=_src(image), box=d.box,
                        individual_name=r.name, sift=(pts, des) if pts is not None else None)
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
