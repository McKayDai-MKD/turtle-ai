# src/turtle_ai/bootstrap.py
"""Download/cache model weights, China-network aware."""
import os
from dataclasses import dataclass

from .config import CACHE_DIR, DETECTOR_MODEL


@dataclass
class BootStatus:
    clip_ok: bool
    yolo_ok: bool
    message: str


def ensure_models() -> BootStatus:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # CLIP (open_clip) pulls from huggingface.co, blocked in mainland China.
    # Use the domestic mirror unless the user overrides it.
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    # CLIP via domestic mirror (cached after first run).
    try:
        from .embedder import CarapaceEmbedder
        CarapaceEmbedder()
        clip_ok = True
    except Exception as e:
        return BootStatus(False, False, f"CLIP 加载失败: {e}")

    # YOLO-World: prefer a locally-fetched weight. Never try github here —
    # it is blocked/unreliable in China and the weight is not on the HF mirror.
    local = CACHE_DIR / DETECTOR_MODEL
    if local.exists():
        try:
            from .detector import TurtleDetector
            TurtleDetector()            # loads local, no network
            return BootStatus(True, True, "models ready (CLIP + YOLO-World)")
        except Exception as e:
            return BootStatus(True, False, f"YOLO 权重加载失败: {e}")
    return BootStatus(
        True, False,
        "CLIP 就绪。缺 YOLO-World 权重：请手动下载 yolov8s-worldv2.pt 放到 models/ "
        "(见 README「国内网络」)。"
    )
