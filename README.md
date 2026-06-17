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
