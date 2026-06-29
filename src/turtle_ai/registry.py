# src/turtle_ai/registry.py
"""Named-turtle view over the pool."""
import numpy as np
from .pool import Pool


class Registry:
    def __init__(self, pool: Pool):
        self.pool = pool

    def register(self, name: str, vectors, sifts=None, replace: bool = False, color_fps=None):
        """vectors: 嵌入列表；sifts: (pts,des) 列表；color_fps: 颜色指纹列表（均按位置配对）。
        sifts/color_fps 缺项 → 该观测只存有的部分。"""
        if replace:
            self.pool.forget(name)
        sifts = sifts or []
        color_fps = color_fps or []
        for i, v in enumerate(vectors):
            s = sifts[i] if i < len(sifts) else None
            c = color_fps[i] if i < len(color_fps) else None
            self.pool.append(np.asarray(v, dtype=np.float32), individual_name=name, sift=s, color_fp=c)

    def named_vectors(self) -> dict:
        return self.pool.named_vectors()

    def list_named(self):
        return self.pool.list_named()

    def forget(self, name: str) -> int:
        return self.pool.forget(name)
