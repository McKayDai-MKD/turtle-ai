# src/turtle_ai/color.py
"""颜色指纹：背甲 crop 的 HSV 颜色统计，用于识别后颜色一致性校验。

人眼认龟第一层是颜色（龟11最白、大壮最脏、龟13最深），骨干偏纹理会忽略颜色
（如不够白的框被自信认成龟11）。颜色校验补这层：查询框颜色指纹 vs top1龟指纹
差距大 → 拒识，即使骨干自信也拒。

指纹 = [明度V均值, 亮区占比, 深斑占比, 饱和度S]，全归一化 0-1。
"""
import numpy as np


def color_fingerprint(crop) -> np.ndarray:
    """背甲 crop → 颜色指纹 [V, 亮区, 深斑, 饱和]，0-1 归一化。crop=None 返回 None。"""
    import cv2
    if crop is None or not hasattr(crop, "size") or crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    return np.array([
        float(v.mean()) / 255.0,          # 整体明度：白龟高、脏龟低
        float((v > 180).mean()),          # 亮区占比：龟11~54% 断崖式最高
        float((v < 80).mean()),           # 深斑占比：大壮~38% 断崖式最高
        float(s.mean()) / 255.0,          # 饱和度
    ], dtype=np.float32)


def color_distance(a, b) -> float:
    """两个颜色指纹的距离（加权 L1）。明度/亮区/深斑权重大，饱和小。
    返回 0-1 量级；实测同龟<0.1，龟11 vs 错认框4~0.3。缺任一返回 0（不校验不拒）。"""
    if a is None or b is None:
        return 0.0
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    if a.shape != b.shape:
        return 0.0
    w = np.array([1.0, 1.0, 1.0, 0.3], dtype=np.float32)
    return float((np.abs(a - b) * w).sum() / w.sum())


def color_nearest(query, gallery: dict):
    """颜色最近邻：返回 (name, distance)。gallery={name: fp}。
    用于校验骨干 top1 是否与颜色最近邻一致（不一致=冲突→拒识）。"""
    if query is None or not gallery:
        return None, 0.0
    best_name, best_d = None, 1e9
    for n, fp in gallery.items():
        d = color_distance(query, fp)
        if d < best_d:
            best_name, best_d = n, d
    return best_name, best_d
