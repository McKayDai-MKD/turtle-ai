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

