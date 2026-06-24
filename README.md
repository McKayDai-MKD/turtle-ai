# turtle-ai

乌龟 AI 识别 MVP（零训练）。详见 `../../docs/superpowers/specs/2026-06-17-turtle-ai-mvp-design.md`。

## 安装

```bash
cd codes/turtle-ai
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## 使用

```bash
turtleai bootstrap
turtleai register 大壮 samples/dazhuang/*.jpg
turtleai recognize photo.jpg --out out.jpg
turtleai discover samples/mixed
turtleai name #1 大壮
```

## 分析师报告（可选，需 Kimi）

`report` 把观测日志汇总成中文状态报告。无 Kimi token 自动走离线 stub：

```bash
# 配置 token（二选一）
export KIMI_AUTH_TOKEN=<token>            # 或填到 secrets/kimi.env（见 secrets/kimi.env.example）
turtleai report                           # 全部龟
turtleai report --turtle 大壮 --since 2026-06-18 --out report.md
turtleai report --no-llm                  # 强制离线 stub（不计费）
```

> token 即 `claude/aliyun-bailian-coding-plan-kimi.json` 里的 `ANTHROPIC_AUTH_TOKEN`；
> 经阿里云百炼 Anthropic 兼容端点调 kimi-k2.5。无 token 时 `report` 走确定性 stub，核心管线离线不变。

## HTTP API（B2B，可选）

把认龟能力作为多租户 HTTP 服务暴露给别的应用集成（本地优先、成熟再上云）。

```bash
pip install -e ".[api]"                 # fastapi / uvicorn / python-multipart
# data/tenants.json 配租户：
#   {"api_keys": {"<key>": {"tenant_id": "acme", "name": "Acme"}}}
turtleai serve --port 8000
```

端点（前缀 `/v1`；除 health 外都要 `X-API-Key` 头；每租户独立 sqlite + ArcFace 头）：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/v1/health` | 存活探针（不需 key） |
| GET | `/v1/turtles` | 列出本租户的龟 |
| POST | `/v1/turtles` | multipart：`name` + `files[]`（`?replace=true` 清旧） |
| DELETE | `/v1/turtles/{name}` | 删一只龟 |
| POST | `/v1/recognize` | multipart：`file`，`?mode=cascade\|accurate` |

```bash
curl -H "X-API-Key: <key>" -F name=大壮 -F files=@a.jpg -F files=@b.jpg http://localhost:8000/v1/turtles
curl -H "X-API-Key: <key>" -F file=@photo.jpg http://localhost:8000/v1/recognize
# → {"mode":"cascade","items":[{"name":"大壮","score":0.98,"path":"clip","low_confidence":false}]}
```

**两种 mode**：
- `cascade`（默认，快 ~1s）：CLIP 粗排 → 平局才 SIFT 精排。响应带 `low_confidence`——CLIP 险胜（易混龟）时为 `true`，客户端可再 `?mode=accurate` 用 SIFT 复核。本地 `Semaphore(2)` 限流，满载返回 503 + `Retry-After`。
- `accurate`（慢 ~数秒，准 94.7%）：SIFT-first，每检测都过全分辨率纹理匹配。

### 注册多少张图？

每只龟注册的照片数直接决定可靠性——ArcFace 头和 SIFT gallery 都靠它喂：

| 注册图/龟 | 实测 |
|---|---|
| 2 张 | 太少——cascade 在易混龟上会"自信地错"（如 龄D→龄C），即便 `low_confidence` 提示也救不回精度 |
| **≥ 8–10 张** | **推荐下限** |
| 12–21 张 | eval 实测达 94.7%、C↔D 清零 |

要点：**多角度、清晰、龟占满画面**的俯视背甲图最有效；长得像的几只尤其要多拍。SIFT 走全分辨率，原图别压到几百像素（细纹理是命根）。

## 国内网络（无 VPN）

本仓库已针对大陆无 VPN 网络适配，`turtleai bootstrap` 会全自动搞定全部模型，
全程不依赖 github / huggingface.co 直连：

- **CLIP 图像编码器**（open_clip）：经国内镜像 `hf-mirror.com` 下载。
  `turtleai bootstrap` 会自动设置 `HF_ENDPOINT=https://hf-mirror.com`
  （如需可自行覆盖该环境变量）。首次下载后缓存到本地，之后离线可用。

- **YOLO-World 权重**（`yolov8s-worldv2.pt`）：自动从 hf-mirror.com 的
  `Bingsu/yolo-world-mirror` 镜像下载到 `models/`，无需访问 github。

- **YOLO-World 文字编码器**：用 `clip-anytorch`（PyPI，国内可达）。
  `turtleai bootstrap` 会自动安装并修补一个 Python 3.12 的 packaging 兼容问题，
  其权重从 `openaipublic.azureedge.net`（国内可达）自动下载。

**结论**：联网跑一次 `turtleai bootstrap` 即可把所有模型下载/缓存到位，之后全部离线。

