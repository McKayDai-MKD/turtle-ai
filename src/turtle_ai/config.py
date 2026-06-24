# src/turtle_ai/config.py
"""Central configuration. No IO, no imports of heavy libs."""
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent          # .../src/turtle_ai
SRC_DIR = PKG_DIR.parent                            # .../src
ROOT = SRC_DIR.parent                               # .../codes/turtle-ai
CACHE_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
SAMPLES_DIR = ROOT / "samples"
DB_PATH = DATA_DIR / "observations.sqlite"

# Detector (YOLO-World, zero-shot)
DETECTOR_MODEL = "yolov8s-worldv2.pt"
DETECTOR_CLASSES = ["turtle"]
DETECT_CONF = 0.30
# 微调检测器：若存在(models/turtle_yolov8n.pt)则优先于零样本 YOLO-World 使用
# （主理人在自己龟上 fine-tune 的 YOLOv8n；不存在则回退零样本）
FINETUNED_WEIGHTS = CACHE_DIR / "turtle_yolov8n.pt"


def detector_weights() -> str:
    """Prefer a locally-fetched weight in models/ (China-friendly); else the bare
    name (ultralytics will try github)."""
    local = CACHE_DIR / DETECTOR_MODEL
    return str(local) if local.exists() else DETECTOR_MODEL

# Embedder (CLIP)
EMBED_MODEL = "ViT-B-32"
EMBED_PRETRAINED = "openai"
VEC_DIM = 512

# Matching
MATCH_THRESHOLD = 0.80

# Clustering
MIN_CLUSTER_SIZE = 3
MIN_DISCOVER_OBS = 10

# Video
VIDEO_EVERY = 15

# Analyst / Kimi (分析师)
KIMI_BASE_URL = "https://coding.dashscope.aliyuncs.com/apps/anthropic"
KIMI_MODEL = "kimi-k2.5"
KIMI_MAX_TOKENS = 1024
ANALYST_STALE_HOURS = 24   # 最后出现距今超过此值 → warning
