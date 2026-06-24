# tests/conftest.py
"""Fakes so pipeline/cli tests run without loading YOLO/CLIP.

Deterministic by construction: each distinct source string gets a unique
one-hot axis in the order it is first seen, so two different sources NEVER
collide (orthogonal → cosine 0). This makes clustering/identification tests
stable across runs (unlike Python's salted str hash()).
"""
import numpy as np


class FakeDetector:
    def __init__(self, dim=8):
        self.dim = dim
        self._axes: dict[str, int] = {}

    def _axis_for(self, src: str) -> np.ndarray:
        if src not in self._axes:
            self._axes[src] = len(self._axes) % self.dim
        a = np.zeros(self.dim, dtype=np.float32)
        a[self._axes[src]] = 1.0
        return a

    def detect(self, image):
        from turtle_ai.detector import Detection
        d = Detection(box=(0, 0, 8, 8), crop=np.ones((8, 8, 3), dtype=np.uint8), conf=0.95)
        d.axis = self._axis_for(str(image))     # stashed for the embedder
        return [d]


class FakeEmbedder:
    def embed(self, crop_or_detection):
        axis = getattr(crop_or_detection, "axis", None)
        if axis is None:
            axis = np.zeros(8, dtype=np.float32); axis[0] = 1.0
        return axis / (np.linalg.norm(axis) + 1e-12)

    def embed_batch(self, crops):
        return np.stack([self.embed(c) for c in crops])


class FakeLocalizer:
    """合成 SIFT 特征：由 Detection 上 stash 的 .axis 决定（对齐 FakeEmbedder 读 .axis）。
    描述子用按 axis idx 播种的随机矩阵（行各不相同）——同源→同描述子→RANSAC 全内点；
    异源→独立随机→近似正交→0 内点（与 test_sift._feat 同构，已验证）。点云跨源相同。"""
    def extract(self, detection_or_crop):
        axis = getattr(detection_or_crop, "axis", None)
        if axis is None:
            return None, None
        idx = int(np.argmax(axis))
        rng = np.random.default_rng(idx)
        n = 20
        pts = (rng.random((n, 2)) * 200).astype(np.float32)      # 非共线，同源→同点云
        des = rng.standard_normal((n, 128)).astype(np.float32)
        des /= np.linalg.norm(des, axis=1, keepdims=True) + 1e-9
        return pts, des
