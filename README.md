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

## 国内网络（无 VPN）

本仓库已针对大陆无 VPN 网络适配，分两块：

- **CLIP 权重**：自动走国内镜像 `hf-mirror.com`。`turtleai bootstrap` 已默认设置
  `HF_ENDPOINT=https://hf-mirror.com`，需要的话可自行覆盖：
  ```bash
  export HF_ENDPOINT=https://hf-mirror.com   # 或别的镜像
  ```
  首次下载后会缓存到本地，之后离线可用。

- **YOLO-World 权重**（`yolov8s-worldv2.pt`）：不在 HF 镜像上，需手动下载一次。
  github 在国内浏览器一般可访问（慢但能下；或用你常用的 github 加速），直链：
  ```
  https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s-worldv2.pt
  ```
  下载后放到 `codes/turtle-ai/models/`。之后 `turtleai bootstrap` 与识别全部离线/本地，
  不会再卡在 github 上。

