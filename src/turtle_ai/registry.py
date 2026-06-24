# src/turtle_ai/registry.py
"""Named-turtle view over the pool."""
import numpy as np
from .pool import Pool


class Registry:
    def __init__(self, pool: Pool):
        self.pool = pool

    def register(self, name: str, vectors, sifts=None, replace: bool = False):
        """vectors: CLIP 嵌入列表；sifts: 对应的 (pts,des) 列表（可选，按位置配对）。
        sifts 缺项或为 None → 该观测只存 CLIP（recognize 时走 CLIP 回退）。"""
        if replace:
            self.pool.forget(name)
        sifts = sifts or []
        for i, v in enumerate(vectors):
            s = sifts[i] if i < len(sifts) else None
            self.pool.append(np.asarray(v, dtype=np.float32), individual_name=name, sift=s)

    def named_vectors(self) -> dict:
        return self.pool.named_vectors()

    def list_named(self):
        return self.pool.list_named()

    def forget(self, name: str) -> int:
        return self.pool.forget(name)
