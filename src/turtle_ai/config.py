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
# 微调检测器：多龟同框 fine-tune 的 YOLOv8n（33图153框标注，mAP50=0.95，能框出多只龟）。
# 旧的 turtle_yolov8n.pt 是单龟满画幅 fine-tune，同框只框1只，已弃用。
# 不存在则回退零样本 YOLO-World。
FINETUNED_WEIGHTS = CACHE_DIR / "turtle_multi.pt"


def detector_weights() -> str:
    """Prefer a locally-fetched weight in models/ (China-friendly); else the bare
    name (ultralytics will try github)."""
    local = CACHE_DIR / DETECTOR_MODEL
    return str(local) if local.exists() else DETECTOR_MODEL

# Embedder (CLIP) — 旧嵌入器，512 维。难分变异龟区分不开，仅作 fallback/历史兼容。
EMBED_MODEL = "ViT-B-32"
EMBED_PRETRAINED = "openai"
VEC_DIM = 512

# 龟个体嵌入骨干（re-ID，开放世界正解）：ResNet18 冻骨干 + ArcFace 投影头 → 128 维归一化嵌入。
# 训一次全网共用，新龟注册=抽嵌入入库零重训（替代 CLIP+ArcFace头 整条链）。
# 训练见 scripts/embed_train.py；留一法同域 100%、6只难分变异龟全分开。
EMBED_BACKBONE_PATH = CACHE_DIR / "turtle_embed.pt"   # 训练产物存这里（embed_train.py 默认存 data/embed/，部署时拷到 models/）
EMBED_BACKBONE_DIM = 128
EMBED_BACKBONE_THRESHOLD = 0.60   # 跨域余弦阈值；<此值标 unknown。真大壮跨域~0.64-0.75，错认黄缘~0.51，0.60 分开
EMBED_BACKBONE_MARGIN = 0.08      # top1-top2 margin 阈值；<此值=模型犹豫→拒识标 unknown（开集拒识，不误剔小龟）
# 可见度过滤：检测框内"低饱和像素占比"（=背景占比）。背甲露出少→背景多→占比高。
# >此值=龟不完整/只露头（人眼也难认）→跳过识别不送骨干（不误剔小龟：小龟完整时背甲占满框占比低）。
# 实测：完整龟<35%，部分露出>40%，取 0.40。
VISIBILITY_BG_RATIO = 0.40
# 颜色校验：骨干 top1 后校验查询框颜色指纹 vs top1龟指纹距离。>此值=颜色不符→拒识。
# 实测同龟<0.1，龟11 vs 错认框4~0.3。骨干偏纹理忽略颜色（不够白认成龟11），颜色校验补这层。
COLOR_DISTANCE_MAX = 0.15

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
