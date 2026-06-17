# tests/test_registry.py
import numpy as np
from turtle_ai.pool import Pool
from turtle_ai.registry import Registry


def _v(x):
    v = np.array(x, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_register_then_named_vectors(tmp_path):
    with Pool(tmp_path / "t.sqlite") as p:
        reg = Registry(p)
        reg.register("大壮", [_v([1, 0]), _v([0.9, 0.1])])
        named = reg.named_vectors()
        assert set(named) == {"大壮"}
        assert reg.list_named() == [("大壮", 2)]


def test_register_replace_clears_first(tmp_path):
    with Pool(tmp_path / "t.sqlite") as p:
        reg = Registry(p)
        reg.register("大壮", [_v([1, 0]), _v([0.9, 0.1])])
        reg.register("大壮", [_v([0, 1])], replace=True)
        assert reg.named_vectors()["大壮"].shape == (1, 2)


def test_forget(tmp_path):
    with Pool(tmp_path / "t.sqlite") as p:
        reg = Registry(p)
        reg.register("大壮", [_v([1, 0])])
        assert reg.forget("大壮") == 1
        assert reg.named_vectors() == {}
