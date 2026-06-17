"""Model bootstrap — China-network friendly (no github / huggingface.co direct).

Ensures, all via domestic/reachable hosts:
  * CLIP image encoder (open_clip) via hf-mirror.com (HF_ENDPOINT)
  * YOLO-World weight from the Bingsu hf-mirror mirror (github blocked in CN)
  * OpenAI CLIP text encoder (for YOLO-World text prompts) via clip-anytorch
    (PyPI) + a packaging-import fix, weight from openaipublic.azureedge.net
"""
import os
import urllib.request
from dataclasses import dataclass

from .config import CACHE_DIR, DETECTOR_MODEL

HF_MIRROR = "https://hf-mirror.com"
YOLO_WORLD_URL = f"{HF_MIRROR}/Bingsu/yolo-world-mirror/resolve/main/{DETECTOR_MODEL}"


@dataclass
class BootStatus:
    clip_ok: bool
    yolo_ok: bool
    message: str


def _patch_clip_packaging() -> None:
    """clip-anytorch uses `from pkg_resources import packaging` (removed in new
    setuptools) and `packaging.version.parse` (removed in new packaging). Patch
    idempotently. Safe to call whether or not clip is importable."""
    try:
        import clip
        p = os.path.join(os.path.dirname(clip.__file__), "clip.py")
        with open(p, encoding="utf-8") as f:
            s = f.read()
        if "from pkg_resources import packaging" in s:
            s = s.replace("from pkg_resources import packaging",
                          "from packaging.version import Version")
            s = s.replace("packaging.version.parse(", "Version(")
            with open(p, "w", encoding="utf-8") as f:
                f.write(s)
    except Exception:
        pass  # clip not installed yet / not needed


def _download(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)


def ensure_models() -> BootStatus:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_ENDPOINT", HF_MIRROR)  # CLIP (open_clip) via domestic mirror

    # 1) CLIP image encoder (open_clip) via mirror
    try:
        from .embedder import CarapaceEmbedder
        CarapaceEmbedder()
        clip_ok = True
    except Exception as e:
        return BootStatus(False, False, f"CLIP 加载失败: {e}")

    # 2) YOLO-World weight from hf-mirror (github blocked in China)
    local = CACHE_DIR / DETECTOR_MODEL
    if not local.exists() or local.stat().st_size < 1_000_000:
        try:
            _download(YOLO_WORLD_URL, str(local))
        except Exception as e:
            return BootStatus(True, False,
                              f"YOLO 权重下载失败: {e}（可手动放到 models/{DETECTOR_MODEL}）")

    # 3) YOLO-World needs OpenAI CLIP text encoder -> fix clip-anytorch, then load
    _patch_clip_packaging()
    try:
        from .detector import TurtleDetector
        TurtleDetector()  # local YOLO + CLIP text weight (azureedge, reachable)
        return BootStatus(True, True, "models ready (CLIP + YOLO-World)")
    except Exception as e:
        return BootStatus(True, False, f"YOLO 加载失败: {e}")
