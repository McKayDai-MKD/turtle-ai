# src/turtle_ai/sift.py
"""SIFT 局部描述子：全分辨率龟背纹理指纹（个体识别 v1.3）。

extract() 在检测器 crop 上提 SIFT 关键点+描述子；match_sift() 用 FLANN+Lowe+RANSAC
数几何一致内点做同一个体判别。返回 matcher.MatchResult，与 cosine match 同形可替换。

为什么这条路成立：龟背角质生长纹是个体唯一的（类指纹），只在全分辨率下存活——
CLIP 内部 224px 会压没这套微纹理（见 memory: turtle-recognition-fullres-sift）。
Detection.crop 已排除背景，故不再中心裁剪。
"""
import numpy as np

from .config import (SIFT_MAX_FEATURES, SIFT_LOWE, SIFT_RANSAC, SIFT_MIN_INLIERS,
                     CLAHE_CLIP, CLAHE_TILE)
from .matcher import MatchResult

_FLANN = None        # lazy（cv2 重，不在模块加载时导入；对齐 embedder.py）
_SIFT = None
_MIN_KP = 8          # 少于此无法稳定估计单应


def _flann():
    global _FLANN
    if _FLANN is None:
        import cv2
        _FLANN = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 50})
    return _FLANN


def _sift():
    global _SIFT
    if _SIFT is None:
        import cv2
        _SIFT = cv2.SIFT_create(nfeatures=SIFT_MAX_FEATURES)
    return _SIFT


class SIFTExtractor:
    """全尺寸 crop → 灰度+CLAHE(减湿壳反光) → SIFT。无中心裁剪：Detection.crop 已排除背景。"""

    def extract(self, detection_or_crop):
        """接受 Detection 或裸 crop（对齐 embedder.embed：getattr .crop）。返回
        (pts[N,2] float32, des[N,128] float32)；关键点不足返回 (None, None)。"""
        crop_bgr = getattr(detection_or_crop, "crop", detection_or_crop)
        if crop_bgr is None or not hasattr(crop_bgr, "size") or crop_bgr.size == 0:
            return None, None
        import cv2
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE).apply(gray)
        kp, des = _sift().detectAndCompute(gray, None)
        if des is None or len(des) < _MIN_KP:
            return None, None
        pts = np.float32([k.pt for k in kp])
        return pts, np.asarray(des, dtype=np.float32)


def _inliers(pts_a, des_a, pts_b, des_b, lowe=SIFT_LOWE, ransac=SIFT_RANSAC):
    """两图几何一致匹配数（FLANN+Lowe+RANSAC 单应内点）。"""
    if des_a is None or des_b is None or len(des_a) < _MIN_KP or len(des_b) < _MIN_KP:
        return 0
    try:
        raw = _flann().knnMatch(np.asarray(des_a, np.float32), np.asarray(des_b, np.float32), k=2)
    except Exception:                       # cv2.error 等
        return 0
    good = [m for m, n in (p for p in raw if len(p) == 2) if m.distance < lowe * n.distance]
    if len(good) < _MIN_KP:
        return len(good)
    src = np.float32([pts_a[m.queryIdx] for m in good]).reshape(-1, 1, 2)
    dst = np.float32([pts_b[m.trainIdx] for m in good]).reshape(-1, 1, 2)
    import cv2
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac)
    return int(mask.sum()) if mask is not None else 0


def match_sift(q_pts, q_des, gallery, min_inliers=SIFT_MIN_INLIERS):
    """gallery: {name: list[(pts, des)]}。逐图比内点取最大；≥ min_inliers 返回该名，否则 None。
    返回 MatchResult（score=内点数），与 matcher.match 同形，可在 recognize 里替换。"""
    if q_pts is None or q_des is None or not gallery:
        return MatchResult(None, 0.0)
    best_name, best = None, 0
    for name, imgs in gallery.items():
        for g_pts, g_des in imgs:
            n = _inliers(q_pts, q_des, g_pts, g_des)
            if n > best:
                best_name, best = name, n
    if best >= min_inliers:
        return MatchResult(best_name, float(best))
    return MatchResult(None, float(best))
