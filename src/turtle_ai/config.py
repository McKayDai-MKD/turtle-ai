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
# ArcFace 判别空间的匹配阈值（同个体~0.75、异个体~-0.2，取 0.3 干净分开）
MATCH_THRESHOLD_ARC = 0.30
# ArcFace 头：register 后自动训练存档；recognize 载入做判别匹配。不存在则用 raw CLIP
HEAD_PATH = CACHE_DIR / "turtle_arcface.pt"

# SIFT 局部描述子（个体识别 v1.3）：全分辨率龟背纹理指纹匹配，primary 认龟路径。
# detect 出来的 crop 已排除背景，直接全尺寸提 SIFT（不再中心裁剪）。
SIFT_MAX_FEATURES = 4000      # 每图关键点上限（POC 值；crop 比 POC 中心裁剪更紧，是上限不是下限）
SIFT_LOWE = 0.75              # Lowe 比值测试阈值
SIFT_RANSAC = 5.0             # RANSAC 单应内点像素阈值
SIFT_MIN_INLIERS = 12         # 低于此内点数视为不匹配 → 回退 CLIP
CLAHE_CLIP = 2.0              # 提特征前 CLAHE 去光照不均（湿壳反光）
CLAHE_TILE = (8, 8)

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

# B2B HTTP API（多租户，本地优先）
TENANTS_DIR = DATA_DIR / "tenants"          # 每租户：<id>.sqlite + <id>/arcface.pt
TENANTS_JSON = DATA_DIR / "tenants.json"    # {api_keys: {key: {tenant_id, name}}}
API_PREFIX = "/v1"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024         # 单文件 10 MiB

# 级联（cascade_spike.py 验证：τ=.30/δ=.05 → 89.5% 精度、SIFT 触发 5%、822ms/q）
CASCADE_TAU = 0.30          # ArcFace 空间 top1 自信阈值
CASCADE_DELTA = 0.05        # top1-top2 margin ≥ 此值才跳过 SIFT
CASCADE_TAU_RAW = 0.80      # 无 ArcFace 头（1 龄冷启动）时用 raw CLIP 余弦阈值
CASCADE_TOPK = 3            # SIFT 只比 top-K 候选龟（核心提速：过滤 gallery dict）
CASCADE_LOWCONF = 0.15      # clip 路径 margin<此值 → low_confidence（建议 accurate 复核）
INFER_CONCURRENCY = 2       # asyncio.Semaphore；溢出 → 503 + Retry-After（no-AVX2 2-CPU）
