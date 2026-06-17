# turtle-ai 更新记录

## v0.1.0 — 零训练龟识别 MVP（2026-06-17）

「懂架构的养龟佬」乌龟 AI 应用的第一版：以摄像头为核心、**零训练、纯本地**的龟识别管线。
开发者把「认龟」配好一次，用户只需给自己的龟拍几张俯视背甲照「注册」，系统就能认出谁是谁；
不注册也能自动发现并聚类出几只龟，事后命名、历史回填。

### 能做什么
- **检测**：YOLO-World 零样本，文字 prompt `turtle` 即可框出龟（无需训练）
- **注册（Shell ID）**：拍 3–5 张俯视背甲照 → CLIP 抽 512 维向量 → 入库
- **识别**：丢图/视频 → 框龟 → 余弦 best-of 匹配 → 「大壮 0.9」或 `unknown`
- **自动发现**：`discover` 用 HDBSCAN 把未命名观测聚成 龟#1/#2…，`name #1 大壮` 后历史回填
- 七命令 CLI：`bootstrap / register / recognize / discover / name / list / forget`
- 纯 CPU、离线、CLI 驱动

### 技术栈
Python 3.12 · ultralytics YOLO-World · open-clip (CLIP) · scikit-learn HDBSCAN · opencv · SQLite · click

### 怎么跑（国内无 VPN 一键）
```bash
cd codes/turtle-ai
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
turtleai bootstrap        # 自动经国内镜像下载全部权重（CLIP + YOLO-World + 文字编码器）
turtleai register 大壮 <你的俯视背甲图>...
turtleai recognize <某张图> --out out.jpg
turtleai discover <图片文件夹>
```

### 诚实的边界（已知限制）
- **相似龟分不开**：现成 CLIP 对不同*物种*龟的余弦间距仅 ~0.09（自配自 1.0、跨物种 0.91）。
  差异明显的龟能分；相似个体（同种同龄）需 V1.1 微调嵌入（度量学习）。
- **样例图非实拍**：`samples/` 是物种营销配图（检测弱、置信度 0.34–0.59）；真验证需换成龟缸俯视实拍。
- **不包含**：实时摄像头流、App/网页、Kimi 健康报告、树莓派部署、微调——都是后续版本的事。

### 国内网络方案（关键，给同样环境的人）
huggingface.co / github.com 被墙。本项目全走国内可达源：
- **CLIP / HF 模型** → `HF_ENDPOINT=https://hf-mirror.com`（bootstrap 已默认设）
- **YOLO-World 权重** → `hf-mirror.com/Bingsu/yolo-world-mirror`（github 加速代理对 ultralytics 资产返回 404，用不了）
- **YOLO-World 文字编码器** → PyPI 装 `clip-anytorch`，bootstrap 自动修一个 py3.12 packaging 兼容 bug；文字权重从 `openaipublic.azureedge.net`（国内可达）下
- **torch/torchvision 必须用 CPU index**，否则 PyPI 拉到 CUDA 版 torchvision 会撑爆 `import torch`
- 端到端已在国内网络实测通过：register → recognize「大壮 1.00」→ discover → name 回填

### 产出物
- 设计规格：`docs/superpowers/specs/2026-06-17-turtle-ai-mvp-design.md`
- 实施计划：`docs/superpowers/plans/2026-06-17-turtle-ai-mvp.md`
- 代码：本仓 `src/turtle_ai/`（17 提交；24 单元/管线测试 + 5 模型测试）

### 下一步（V1.1+）
- 相似龟精度：Colab 微调检测器（Roboflow 公开龟数据）+ 度量学习嵌入（ArcFace/triplet）
- Kimi「分析师」：事件触发的健康/行为自然语言报告
- 实时摄像头流、小程序、树莓派 5 + 3D 打印俯视支架
