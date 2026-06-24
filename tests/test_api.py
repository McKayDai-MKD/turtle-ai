# tests/test_api.py
"""API 集成测：TestClient + 注入 fakes（不走真模型）。覆盖闭环、鉴权、租户隔离、mode、错误码。"""
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from turtle_ai import api as api_mod
from turtle_ai.api import ModelsState, TenantRegistry, create_app
from turtle_ai.pipeline import Recognition
from conftest import FakeDetector, FakeEmbedder, FakeLocalizer


def _img(seed):
    rng = np.random.default_rng(seed)
    _, buf = cv2.imencode(".jpg", rng.integers(0, 256, (32, 32, 3), dtype=np.uint8))
    return buf.tobytes()


def _h(key):
    return {"X-API-Key": key}


def _client(tmp_path, monkeypatch, keys=None, models=None):
    """keys: {api_key: tenant_id}；models 缺省用 fakes。"""
    monkeypatch.setattr(api_mod, "TENANTS_DIR", tmp_path / "tenants")
    keys = keys or {"keyA": "tenantA"}
    tj = tmp_path / "tenants.json"
    tj.write_text(json.dumps({"api_keys": {k: {"tenant_id": t, "name": t} for k, t in keys.items()}}))
    app = create_app(models=models or ModelsState(FakeDetector(), FakeEmbedder(), FakeLocalizer()),
                     tenants=TenantRegistry(tj))
    return TestClient(app)


class _NoDetect:
    backend = "fake"

    def detect(self, image):
        return []


def test_health_no_auth(tmp_path, monkeypatch):
    with _client(tmp_path, monkeypatch) as c:
        r = c.get("/v1/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"


def test_missing_api_key_401(tmp_path, monkeypatch):
    with _client(tmp_path, monkeypatch) as c:
        assert c.get("/v1/turtles").status_code == 401
        assert c.get("/v1/health").status_code == 200      # health 不需要 key


def test_register_then_recognize_closed_loop(tmp_path, monkeypatch):
    img = _img(1)
    with _client(tmp_path, monkeypatch) as c:
        r = c.post("/v1/turtles", headers=_h("keyA"), data={"name": "大壮"},
                   files=[("files", ("a.jpg", img, "image/jpeg"))])
        assert r.status_code == 200, r.text
        assert r.json()["name"] == "大壮" and r.json()["registered"] == 1
        r = c.post("/v1/recognize", headers=_h("keyA"),
                   files=[("file", ("a.jpg", img, "image/jpeg"))])
        assert r.status_code == 200
        body = r.json()
        assert body["mode"] == "cascade"
        assert body["items"][0]["name"] == "大壮"
        assert body["items"][0]["path"] == "clip"           # 1 龄冷启动 raw CLIP 自信命中
        assert body["items"][0]["low_confidence"] is False  # margin 大 → 不标记


def test_recognize_unknown_returns_null(tmp_path, monkeypatch):
    with _client(tmp_path, monkeypatch) as c:
        c.post("/v1/turtles", headers=_h("keyA"), data={"name": "大壮"},
               files=[("files", ("a.jpg", _img(1), "image/jpeg"))])
        r = c.post("/v1/recognize", headers=_h("keyA"),
                   files=[("file", ("b.jpg", _img(2), "image/jpeg"))])   # 不同图 → 不同 axis
        body = r.json()
        assert r.status_code == 200
        assert body["items"][0]["name"] is None
        assert body["items"][0]["path"] == "unknown"


def test_tenant_isolation(tmp_path, monkeypatch):
    keys = {"keyA": "tenantA", "keyB": "tenantB"}
    with _client(tmp_path, monkeypatch, keys=keys) as c:
        c.post("/v1/turtles", headers=_h("keyA"), data={"name": "大壮"},
               files=[("files", ("a.jpg", _img(1), "image/jpeg"))])
        # B 看不到 A 的龟
        assert c.get("/v1/turtles", headers=_h("keyB")).json()["turtles"] == []
        r = c.post("/v1/recognize", headers=_h("keyB"),
                   files=[("file", ("a.jpg", _img(1), "image/jpeg"))])
        assert r.json()["items"][0]["name"] is None         # B 的空 gallery → unknown


def test_mode_accurate_uses_pipeline(tmp_path, monkeypatch):
    import turtle_ai.pipeline as pl
    called = {"n": 0}

    def fake_recognize(image, detector, embedder, pool, **kw):
        called["n"] += 1
        return [Recognition(name="大壮", score=0.9, box=(0, 0, 4, 4), conf=0.9)]

    monkeypatch.setattr(pl, "recognize", fake_recognize)
    with _client(tmp_path, monkeypatch) as c:
        r = c.post("/v1/recognize?mode=accurate", headers=_h("keyA"),
                   files=[("file", ("a.jpg", _img(1), "image/jpeg"))])
        assert r.status_code == 200 and called["n"] == 1
        assert r.json()["mode"] == "accurate"
        assert r.json()["items"][0]["name"] == "大壮"


def test_register_no_detection_422(tmp_path, monkeypatch):
    models = ModelsState(_NoDetect(), FakeEmbedder(), FakeLocalizer())
    with _client(tmp_path, monkeypatch, models=models) as c:
        r = c.post("/v1/turtles", headers=_h("keyA"), data={"name": "x"},
                   files=[("files", ("a.jpg", _img(1), "image/jpeg"))])
        assert r.status_code == 422


def test_delete_then_gone(tmp_path, monkeypatch):
    with _client(tmp_path, monkeypatch) as c:
        c.post("/v1/turtles", headers=_h("keyA"), data={"name": "大壮"},
               files=[("files", ("a.jpg", _img(1), "image/jpeg"))])
        assert c.delete("/v1/turtles/大壮", headers=_h("keyA")).status_code == 200
        assert c.get("/v1/turtles", headers=_h("keyA")).json()["turtles"] == []
        assert c.delete("/v1/turtles/大壮", headers=_h("keyA")).status_code == 404


def test_upload_too_large_413(tmp_path, monkeypatch):
    monkeypatch.setattr(api_mod, "MAX_UPLOAD_BYTES", 100)
    with _client(tmp_path, monkeypatch) as c:
        r = c.post("/v1/recognize", headers=_h("keyA"),
                   files=[("file", ("a.jpg", _img(1), "image/jpeg"))])
        assert r.status_code == 413
