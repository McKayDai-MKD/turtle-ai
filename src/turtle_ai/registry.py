# src/turtle_ai/registry.py
"""Named-turtle view over the pool."""
import numpy as np
from .pool import Pool


class Registry:
    def __init__(self, pool: Pool):
        self.pool = pool

    def register(self, name: str, vectors, replace: bool = False):
        if replace:
            self.pool.forget(name)
        for v in vectors:
            self.pool.append(np.asarray(v, dtype=np.float32), individual_name=name)

    def named_vectors(self) -> dict:
        return self.pool.named_vectors()

    def list_named(self):
        return self.pool.list_named()

    def forget(self, name: str) -> int:
        return self.pool.forget(name)
