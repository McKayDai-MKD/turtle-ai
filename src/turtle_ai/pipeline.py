# src/turtle_ai/pipeline.py
"""Orchestration: recognize() and discover()."""
from dataclasses import dataclass
from datetime import datetime
import numpy as np

from .matcher import match, match_with_margin, MatchResult
from .sift import match_sift
from .config import (MATCH_THRESHOLD, MATCH_THRESHOLD_ARC, MIN_DISCOVER_OBS,
                     MIN_CLUSTER_SIZE, SIFT_MIN_INLIERS, EMBED_BACKBONE_MARGIN,
                     VISIBILITY_BG_RATIO)


def _visibility_ok(crop, max_bg_ratio=VISIBILITY_BG_RATIO):
    """框内背景占比：低饱和像素(<40)占比。占比高=背景多=龟不完整/只露头。
    >max_bg_ratio 视为可见度不足（人眼也难认），跳过识别。小龟完整时背甲占满框占比低，不误剔。
    极小 crop（<32x32，如测试合成/缩略）直接放行，不判可见度。"""
    import cv2
    if crop is None or not hasattr(crop, "size") or crop.size == 0:
        return False
    if crop.shape[0] < 32 or crop.shape[1] < 32:
        return True
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return float((hsv[:, :, 1] < 40).mean()) <= max_bg_ratio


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
               localizer=None, sift_min_inliers=SIFT_MIN_INLIERS, log=True,
               min_margin=0.0):
    """检测→匹配。localizer(SIFT) 在场且该龟有 sift 描述子时，优先全分辨率纹理匹配；
    SIFT 不达阈值则逐检测回退 CLIP(+head) cosine。存储始终存 raw CLIP；localizer 在场时
    一并存 sift 描述子（抽取已付成本，留作未来 SIFT discover）。返回 list[Recognition]，
    形状不变 → annotate.draw 直接可用。log=False 时只匹配不入库（API 无状态查询用）。
    min_margin>0 时走开集拒识：top1-top2 margin 不足→标 unknown（不硬塞 ID，不误剔小龟）。"""
    named = pool.named_vectors()
    if head is not None:
        from .head import project
        named = {n: project(np.asarray(m), head) for n, m in named.items()}
        thr = arc_threshold
    else:
        thr = threshold
    sift_gallery = pool.named_sift() if localizer is not None else None
    color_gallery = pool.named_color()                          # {name: color_fp} 颜色校验用
    from .color import color_fingerprint, color_distance, color_nearest
    from .config import COLOR_DISTANCE_MAX
    recs = []
    for d in detector.detect(image):
        # 可见度过滤：背甲露出不足（背景占比高）→ 跳过识别，标 None（不送骨干，不误剔小龟）
        if not _visibility_ok(d.crop):
            recs.append(Recognition(None, 0.0, d.box, d.conf))
            continue
        v = embedder.embed(d)                                  # raw CLIP（存原始 + CLIP 回退）
        v_match = project(v, head) if head is not None else v
        if min_margin > 0:
            r, _margin, _s2 = match_with_margin(v_match, named, thr, min_margin)  # 骨干开集拒识
        else:
            r = match(v_match, named, thr)                         # CLIP 结果（基线 / 回退）
        pts, des = None, None
        if localizer is not None and sift_gallery:
            pts, des = localizer.extract(d)
            if pts is not None:
                rs = match_sift(pts, des, sift_gallery, sift_min_inliers)
                if rs.name is not None:
                    r = rs                                     # SIFT 命中 → 采用
        # 颜色校验（均值法）：骨干/SIFT 认出后，校验查询框颜色 vs 该龟颜色指纹均值。
        # 冲突拒识：颜色最近邻≠骨干top1 且明显更近 → 拒（龟12被认龟11，颜色更近龟12）。
        # 注：曾试范围法防同龟光照变化误拒，但龟11/龟12 范围重叠致冲突拒识失效，故用均值法。
        if r.name is not None and color_gallery:
            q_color = color_fingerprint(d.crop)
            cn, cd = color_nearest(q_color, color_gallery)
            if cn is not None and cn != r.name:
                d_top1 = color_distance(q_color, color_gallery.get(r.name))
                if cd < d_top1 - 0.04:                          # 颜色更近别的龟 → 冲突拒识
                    r = MatchResult(None, r.score)
            elif r.name in color_gallery and color_distance(q_color, color_gallery[r.name]) > COLOR_DISTANCE_MAX:
                r = MatchResult(None, r.score)                  # 颜色差距过大 → 拒识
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
