# src/turtle_ai/api.py
"""turtle-ai B2B HTTP API（FastAPI，多租户，级联认龟，本地优先）。

启动一次性加载 detector/CLIP/SIFT；X-API-Key 鉴权；每租户独立 sqlite + ArcFace 头。
recognize 默认 cascade（CLIP-first → top-K SIFT，89.5%/822ms），?mode=accurate 走
SIFT-first 94.7%（pipeline.recognize, log=False 不污染 gallery）。
启动：turtleai serve，或 uvicorn turtle_ai.api:app。
"""
import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile

from .cascade import cascade_recognize
from .config import (API_PREFIX, INFER_CONCURRENCY, MAX_UPLOAD_BYTES, SIFT_MIN_INLIERS,
                     TENANTS_DIR, TENANTS_JSON)
from .pool import Pool
from .registry import Registry

_IMAGE_TYPES = ("image/jpeg", "image/jpg", "image/png", "image/webp")


# ---------------- 租户 / 鉴权 ----------------
class TenantRegistry:
    """api_key → tenant_id 的映射，从 TENANTS_JSON 读（{api_keys:{key:{tenant_id,name}}}）。"""

    def __init__(self, path=TENANTS_JSON):
        self.path = Path(path)
        self._keys: dict = {}
        self.reload()

    def reload(self):
        if not self.path.exists():
            self._keys = {}
            return
        try:
            self._keys = json.loads(self.path.read_text("utf-8")).get("api_keys", {})
        except (json.JSONDecodeError, OSError):
            self._keys = {}

    def lookup(self, api_key):
        rec = self._keys.get(api_key) if api_key else None
        return rec["tenant_id"] if rec else None

    def count(self):
        return len({v["tenant_id"] for v in self._keys.values()})


@dataclass
class TenantStore:
    tenant_id: str

    @property
    def db_path(self):
        return TENANTS_DIR / f"{self.tenant_id}.sqlite"

    @property
    def head_path(self):
        return TENANTS_DIR / self.tenant_id / "arcface.pt"

    def open_pool(self):
        return Pool(self.db_path)


@dataclass
class ModelsState:
    detector: object
    embedder: object
    sift: object


def _load_real_models() -> ModelsState:
    from .detector import TurtleDetector
    from .embedder import make_embedder
    from .sift import SIFTExtractor
    return ModelsState(TurtleDetector(), make_embedder(), SIFTExtractor())


# ---------------- 图片解码 ----------------
def _decode(file_bytes: bytes, content_type: str | None):
    if content_type and content_type not in _IMAGE_TYPES:
        raise HTTPException(415, f"unsupported content type: {content_type}")
    img = cv2.imdecode(np.frombuffer(file_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(422, "could not decode image")
    return img


def _load_head_if(path: Path):
    if not path.exists():
        return None
    from .head import load_head
    try:
        return load_head(path)
    except Exception:
        return None


# ---------------- 同步重活（在线程池跑） ----------------
def _register_sync(models, store: TenantStore, name, blobs, replace):
    from .color import color_fingerprint
    use_backbone = not getattr(models.embedder, "needs_head", True)
    vecs, sifts, colors = [], [], []
    for b, ct in blobs:
        img = _decode(b, ct)
        ds = models.detector.detect(img)
        if not ds:
            continue
        d = max(ds, key=lambda x: x.conf)
        vecs.append(models.embedder.embed(d))
        if not use_backbone:                                  # 旧 CLIP 才存 SIFT
            sifts.append(models.sift.extract(d))
        colors.append(color_fingerprint(d.crop))
    if not vecs:
        raise HTTPException(422, "no turtle detected in any image")
    with store.open_pool() as pool:
        Registry(pool).register(name, vecs, sifts=sifts or None, replace=replace, color_fps=colors)
        named = pool.named_vectors()
        if not use_backbone and len(named) >= 2:              # 旧 CLIP 才训 ArcFace 头
            from .head import train_head, save_head
            store.head_path.parent.mkdir(parents=True, exist_ok=True)
            save_head(train_head(named), store.head_path)
        gallery = sum(len(v) for v in named.values())
    return len(vecs), gallery


def _recognize_sync(models, store: TenantStore, mode, file_bytes, content_type):
    img = _decode(file_bytes, content_type)
    use_backbone = not getattr(models.embedder, "needs_head", True)
    with store.open_pool() as pool:
        if use_backbone:
            # 新骨干：四层防御（可见度+骨干+margin+颜色校验），log=False 不污染库
            from .pipeline import recognize as run_recognize
            from .config import EMBED_BACKBONE_THRESHOLD, EMBED_BACKBONE_MARGIN
            recs = run_recognize(img, models.detector, models.embedder, pool,
                                 head=None, localizer=None, log=False,
                                 threshold=EMBED_BACKBONE_THRESHOLD,
                                 min_margin=EMBED_BACKBONE_MARGIN)
            return [{"name": r.name, "score": r.score, "box": list(r.box),
                     "conf": r.conf, "path": "backbone", "low_confidence": False} for r in recs]
        # 旧 CLIP：cascade（CLIP粗排→top-K SIFT）
        if mode == "accurate":                               # SIFT-first 94.7%，不入库
            from .pipeline import recognize as run_recognize
            head = _load_head_if(store.head_path)
            recs = run_recognize(img, models.detector, models.embedder, pool,
                                 head=head, localizer=models.sift, log=False)
            return [{"name": r.name, "score": r.score, "box": list(r.box),
                     "conf": r.conf, "path": None, "low_confidence": False} for r in recs]
        named = pool.named_vectors()
        named_sift = pool.named_sift()
        head = _load_head_if(store.head_path)
    items = []
    for d in models.detector.detect(img):
        res = cascade_recognize(d, models.embedder, models.sift, named, named_sift, head=head)
        items.append({"name": res.name, "score": res.score, "box": list(res.box),
                      "conf": res.conf, "path": res.path, "low_confidence": res.low_confidence})
    return items


# ---------------- app ----------------
async def _run(request: Request, fn, *args):
    """有界并发跑 CPU 重活：Semaphore(INFER_CONCURRENCY)，满载即 503 + Retry-After。
    用 sem.locked() 同步判满（wait_for(timeout=0) 在 asyncio 下拿不到锁会误超时）。"""
    sem: asyncio.Semaphore = request.app.state.sem
    if sem.locked():
        raise HTTPException(503, "server busy, retry shortly", headers={"Retry-After": "5"})
    async with sem:
        return await asyncio.to_thread(fn, *args)


def create_app(models: ModelsState | None = None,
               tenants: TenantRegistry | None = None,
               infer_concurrency: int = INFER_CONCURRENCY) -> FastAPI:
    """models/tenants 可注入（测试用 fakes）；默认启动加载真模型 + TENANTS_JSON。"""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        TENANTS_DIR.mkdir(parents=True, exist_ok=True)
        app.state.models = models if models is not None else _load_real_models()
        app.state.tenants = tenants if tenants is not None else TenantRegistry()
        app.state.sem = asyncio.Semaphore(infer_concurrency)
        yield

    app = FastAPI(title="turtle-ai", version="1.0", lifespan=lifespan)

    def get_models(request: Request) -> ModelsState:
        return request.app.state.models

    async def require_tenant(request: Request,
                             x_api_key: str | None = Header(default=None)) -> TenantStore:
        tid = request.app.state.tenants.lookup(x_api_key)
        if not tid:
            raise HTTPException(401, "missing or invalid X-API-Key")
        return TenantStore(tid)

    @app.get(f"{API_PREFIX}/health")
    async def health(request: Request):
        return {"status": "ok",
                "detector": getattr(request.app.state.models.detector, "backend", "?"),
                "tenants": request.app.state.tenants.count()}

    @app.get(f"{API_PREFIX}/turtles")
    async def list_turtles(store: TenantStore = Depends(require_tenant)):
        with store.open_pool() as pool:
            named = pool.list_named()
        return {"turtles": [{"name": n, "observations": c} for n, c in named]}

    @app.post(f"{API_PREFIX}/turtles")
    async def register_turtle(request: Request, name: str = Form(...),
                              files: list[UploadFile] = File(...), replace: bool = Form(False),
                              store: TenantStore = Depends(require_tenant),
                              models: ModelsState = Depends(get_models)):
        blobs = []
        for f in files:
            b = await f.read(MAX_UPLOAD_BYTES + 1)
            if len(b) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "upload too large")
            blobs.append((b, f.content_type))
        registered, gallery = await _run(request, _register_sync, models, store, name, blobs, replace)
        return {"name": name, "registered": registered, "gallery_size": gallery}

    @app.delete(f"{API_PREFIX}/turtles/{{name}}")
    async def delete_turtle(name: str, request: Request,
                            store: TenantStore = Depends(require_tenant)):
        def _del():
            with store.open_pool() as pool:
                n = pool.forget(name)
                if n == 0:
                    raise HTTPException(404, "no such turtle")
                # 头可能掉到 <2 只 → 删头文件，回退 raw CLIP
                if store.head_path.exists() and len(pool.named_vectors()) < 2:
                    store.head_path.unlink(missing_ok=True)
            return n
        n = await _run(request, _del)
        return {"name": name, "deleted": n}

    @app.post(f"{API_PREFIX}/recognize")
    async def recognize(request: Request, mode: str = "cascade", file: UploadFile = File(...),
                        store: TenantStore = Depends(require_tenant),
                        models: ModelsState = Depends(get_models)):
        if mode not in ("cascade", "accurate"):
            raise HTTPException(400, "mode must be 'cascade' or 'accurate'")
        b = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(b) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "upload too large")
        items = await _run(request, _recognize_sync, models, store, mode, b, file.content_type)
        return {"mode": mode, "items": items}

    return app


app = create_app()
