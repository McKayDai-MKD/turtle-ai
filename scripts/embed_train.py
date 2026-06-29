#!/usr/bin/env python3
"""scripts/embed_train.py — 龟个体嵌入骨干训练（re-ID，开放世界正解）。

为什么这个而非 YOLO 多类分类：开放世界（每租户不同龟/龟种/数量、新龟随时注册），
分类要重训不可用；度量学习嵌入骨干训一次全网共用，新龟注册=抽嵌入入库零重训。

架构：ResNet18(ImageNet 预训练, 冻骨干) + ArcFace 投影头(→128维归一化嵌入)。
输入：龟背甲 crop（经检测器裁出）。损失：ArcFace 角度间隔。
CPU 友好（冻骨干只训头，对齐 no-AVX2 约束）。

数据：10 个体龟的注册图（docs/photos/龟A-D + 2026-06-28/frames/reg_龟10-16）。
评测：留一法 top-1（每只龟留 k 张做查询，其余做 gallery），重点看 6 只难分变异龟。

用法:
  python scripts/embed_train.py [--epochs 50] [--leave-out 3]
  python scripts/embed_train.py --eval-only   # 只评测已存骨干
"""
import argparse
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# --- 数据源：10 只龟的注册图（身份确定） ---
REG_SOURCES = {
    "大壮": "/home/mckay/turtle-service/docs/photos/龟A/*.jpg",
    "小青": "/home/mckay/turtle-service/docs/photos/龟B/*.jpg",
    "龟C":  "/home/mckay/turtle-service/docs/photos/龟C/*.jpg",
    "龟D":  "/home/mckay/turtle-service/docs/photos/龟D/*.jpg",
    "龟10": "/home/mckay/turtle-service/docs/photos/2026-06-28/frames/reg_龟10_*.jpg",
    "龟11": "/home/mckay/turtle-service/docs/photos/2026-06-28/frames/reg_龟11_*.jpg",
    "龟12": "/home/mckay/turtle-service/docs/photos/2026-06-28/frames/reg_龟12_*.jpg",
    "龟13": "/home/mckay/turtle-service/docs/photos/2026-06-28/frames/reg_龟13_*.jpg",
    "龟15": "/home/mckay/turtle-service/docs/photos/2026-06-28/frames/reg_龟15_*.jpg",
    "龟16": "/home/mckay/turtle-service/docs/photos/2026-06-28/frames/reg_龟16_*.jpg",
}

# --- 非库龟负样本（other 类）：samples/real 8 物种，含黄缘盒龟。
# 开放世界关键：让模型学会"这类龟不是上述 10 只"，识别时能拒识非库龟（如黄缘被错认成大壮）。
OTHER_SOURCES = {
    "yellow-margined-box-turtle": "samples/real/yellow-margined-box-turtle/*.jpg",  # 黄缘！重点负样本
    "map-turtle":  "samples/real/map-turtle/*.jpg",
    "painted-turtle": "samples/real/painted-turtle/*.jpg",
    "pig-nosed-turtle": "samples/real/pig-nosed-turtle/*.jpg",
    "red-eared-slider": "samples/real/red-eared-slider/*.jpg",
    "snapping-turtle": "samples/real/snapping-turtle/*.jpg",
    "chinese-pond-turtle": "samples/real/chinese-pond-turtle/*.jpg",
    "long-neck-turtle": "samples/real/long-neck-turtle/*.jpg",
}
OTHER_LABEL = "other"   # 所有非库龟种统一归此类

DET_WEIGHTS = "runs/detect/data/det_multi/run/weights/best.pt"
OUT_DIR = Path("data/embed")
BACKBONE_PATH = OUT_DIR / "turtle_embed.pt"

# 难分变异龟（重点看）
HARD_TURTLES = ["小青", "龟C", "龟D", "龟10", "龟15", "龟16"]


# ---------------- 模型 ----------------
class TurtleEmbedder(nn.Module):
    """ResNet18 冻骨干 + ArcFace 投影头。embed() 返回归一化 128 维。"""

    def __init__(self, n_classes, embed_dim=128, s=30.0, m=0.50):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        # 去掉最后 fc，保留到 512 维特征
        self.features = nn.Sequential(*list(backbone.children())[:-1])  # → [N,512,1,1]
        self.features.eval()
        for p in self.features.parameters():
            p.requires_grad = False          # 冻骨干
        self.proj = nn.Linear(512, embed_dim)
        self.arc_weight = nn.Parameter(F.normalize(torch.randn(n_classes, embed_dim), dim=1))
        self.s, self.m = s, m
        self.cos_m, self.sin_m = float(np.cos(m)), float(np.sin(m))
        self.ce = nn.CrossEntropyLoss()

    def embed(self, x):
        with torch.no_grad():
            f = self.features(x).flatten(1)   # 冻骨干，no_grad 提速
        return F.normalize(self.proj(f), dim=1)

    def forward(self, x, labels=None):
        e = self.embed(x)
        if labels is None:
            return e
        w = F.normalize(self.arc_weight, dim=1)
        cos = e @ w.T
        ct = cos.gather(1, labels[:, None]).squeeze(1).clamp(-1 + 1e-7, 1 - 1e-7)
        st = (1 - ct ** 2).sqrt()
        cmt = ct * self.cos_m - st * self.sin_m
        oh = F.one_hot(labels, cos.size(1)).float()
        return self.s * (cos + oh * (cmt - ct).unsqueeze(1))


# ---------------- 数据 ----------------
def _detect_crop(detector, p, conf=0.25):
    """检测一张图，返回最大框的 crop（PIL）或 None。容错：坏图/无框返回 None。"""
    import cv2
    im = cv2.imread(p)
    if im is None:
        return None    # 坏图（如 yellow-margined-box-turtle_18.jpg 读不了）
    try:
        r = detector.predict(p, conf=conf, verbose=False, device="cpu")[0]
    except Exception:
        return None
    if not len(r.boxes):
        return None
    try:
        bb = max(r.boxes, key=lambda x: float(x.conf[0]))
        x1, y1, x2, y2 = [int(t) for t in bb.xyxy[0].tolist()]
    except Exception:
        return None
    crop = im[y1:y2, x1:x2]
    if crop.size < 1000:
        return None
    return Image.fromarray(crop[:, :, ::-1])


def collect_crops(detector):
    """收集训练 crop。返回 {name: [PIL.Image,...]}。
    10 只库龟 + other 类（8 物种非库龟种负样本，统一归 other）。
    other 用零样本 YOLO-World 检测（多龟 best.pt 只学过巴西龟，检测其他龟种会漏）。"""
    import glob
    crops = {}
    for name, pat in REG_SOURCES.items():
        cs = [_detect_crop(detector, p) for p in sorted(glob.glob(pat))]
        crops[name] = [c for c in cs if c]
        print(f"  {name}: {len(crops[name])} crops")

    # other 类：best.pt（学过龟形）+ YOLO-World（零样本通用）双检测器，任一中即用。
    # best.pt 只学巴西龟对黄缘等召回低；YOLO-World 召回高但框糙。组合提高非库龟种覆盖。
    from ultralytics import YOLO
    try:
        world_det = YOLO("models/yolov8s-worldv2.pt")
        if hasattr(world_det, "set_classes"):
            world_det.set_classes(["turtle"])
    except Exception:
        world_det = None
    other_cs = []
    for sp, pat in OTHER_SOURCES.items():
        n0 = len(other_cs)
        for p in sorted(glob.glob(pat)):
            c = _detect_crop(detector, p, conf=0.15)          # best.pt 先试
            if c is None and world_det is not None:
                c = _detect_crop(world_det, p, conf=0.05)     # 零样本兜底
            if c:
                other_cs.append(c)
        print(f"  other/{sp}: +{len(other_cs)-n0}")
    crops[OTHER_LABEL] = other_cs
    print(f"  other 合计: {len(other_cs)} crops（含黄缘等非库龟种负样本）")
    return crops


def collect_pseudo_labels(detector, crops, max_per_turtle=15):
    """域对齐：用现有骨干在多龟同框帧上跑伪标签，挑高置信+颜色通过的 crop 补进训练。
    缓解跨域衰减（注册用高清大图、同框小图域差距）。返回追加的 {name: [PIL]}。"""
    import glob
    from turtle_ai.embedder import make_embedder
    from turtle_ai.matcher import match_with_margin
    from turtle_ai.color import color_fingerprint, color_distance
    from turtle_ai.pool import Pool
    import cv2 as _cv2

    emb = make_embedder()
    with Pool("data/observations.sqlite") as pool:
        named = pool.named_vectors()
        color_gal = pool.named_color()
    if not named:
        print("  (库空，跳过伪标签)")
        return {}

    frames = sorted(glob.glob(
        "/home/mckay/turtle-service/docs/photos/2026-06-28/frames/multi_*.jpg"))[::5]
    pseudo = {}
    for fp in frames:
        img = _cv2.imread(fp)
        if img is None:
            continue
        res = detector.predict(fp, conf=0.25, verbose=False, device="cpu")[0]
        for b in res.boxes:
            x1, y1, x2, y2 = [int(t) for t in b.xyxy[0].tolist()]
            crop = img[y1:y2, x1:x2]
            if crop.size < 1000:
                continue
            hsv = _cv2.cvtColor(crop, _cv2.COLOR_BGR2HSV)
            if (hsv[:, :, 1] < 40).mean() > 0.40:        # 可见度
                continue
            q = emb.embed(crop)
            r, m, _ = match_with_margin(q, named, 0.60, 0.08)
            if r.name is None:
                continue
            qc = color_fingerprint(crop)
            if color_distance(qc, color_gal.get(r.name)) > 0.15:  # 颜色校验
                continue
            if r.score > 0.65 and m > 0.15:              # 高置信
                pseudo.setdefault(r.name, []).append(
                    Image.fromarray(crop[:, :, ::-1]))
    # 每只龟最多 max_per_turtle 个伪标签，避免某只过多偏数据
    out = {}
    for n, cs in pseudo.items():
        out[n] = cs[:max_per_turtle]
    total = sum(len(v) for v in out.values())
    print(f"  伪标签(同框域): {total} crops / {len(out)} 龟 ({', '.join(f'{n}:{len(v)}' for n,v in out.items())})")
    return out


# ImageNet 归一化（ResNet 预训练用）
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def transform(pil_img, train=True, size=224):
    """Resize+增强+归一化 → tensor [3,224,224]。"""
    img = pil_img.convert("RGB").resize((size, size))
    arr = np.array(img).astype(np.float32) / 255.0
    if train:
        if random.random() < 0.5:
            arr = arr[:, ::-1].copy()              # 水平翻转
        # 颜色抖动（亮度/饱和度）
        for c in range(3):
            arr[:, :, c] = np.clip(arr[:, :, c] * random.uniform(0.9, 1.1) +
                                   random.uniform(-0.05, 0.05), 0, 1)
    t = torch.from_numpy(arr).permute(2, 0, 1)
    return (t - _MEAN) / _STD


# ---------------- 训练 ----------------
def train(crops_by_name, epochs=50, lr=1e-3, seed=0, batch=16):
    torch.manual_seed(seed); random.seed(seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    names = sorted(crops_by_name.keys())
    name2idx = {n: i for i, n in enumerate(names)}
    model = TurtleEmbedder(n_classes=len(names))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)

    # 展开成 (crop, label) 列表
    flat = [(c, name2idx[n]) for n in names for c in crops_by_name[n]]
    print(f"\n训练: {len(names)} 类, {len(flat)} crops, {epochs} epoch, batch {batch}")

    model.train()
    for ep in range(epochs):
        random.shuffle(flat)
        total_loss = 0.0
        for i in range(0, len(flat), batch):
            batch_items = flat[i:i + batch]
            xs = torch.stack([transform(c, train=True) for c, _ in batch_items])
            ys = torch.tensor([y for _, y in batch_items]).long()
            logits = model(xs, ys)
            loss = model.ce(logits, ys)
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item() * len(batch_items)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  epoch {ep+1}/{epochs}  loss {total_loss/len(flat):.4f}")

    torch.save({"state_dict": model.state_dict(),
                "names": names,
                "embed_dim": 128}, BACKBONE_PATH)
    print(f"骨干已存: {BACKBONE_PATH}")
    return model, names


# ---------------- 评测：留一法 ----------------
@torch.no_grad()
def embed_all(model, crops_by_name, names, size=224, train_aug=False):
    """返回 {name: [embed_vec,...]}（每个 crop 一个嵌入）。"""
    model.eval()
    out = {}
    for n in names:
        vecs = []
        for c in crops_by_name[n]:
            x = transform(c, train=train_aug, size=size).unsqueeze(0)
            vecs.append(model.embed(x).squeeze(0).numpy())
        out[n] = np.array(vecs)
    return out


def evaluate(model, crops_by_name, names, leave_out=3, seed=0):
    """留一法 top-1（只评库龟，排除 other）+ 黄缘拒识测试。
    other 类不参与留一法（它不是个体），但用于测拒识：黄缘 crop 当查询，应不被认成库龟。"""
    random.seed(seed)
    lib_names = [n for n in names if n != OTHER_LABEL]
    emb = embed_all(model, crops_by_name, names)
    per = {n: [0, 0] for n in lib_names}
    total_hit = total_q = 0
    for _ in range(5):
        queries, gallery = [], []
        for n in lib_names:
            idxs = list(range(len(emb[n])))
            random.shuffle(idxs)
            for i in idxs[:leave_out]:
                queries.append((n, emb[n][i]))
            for i in idxs[leave_out:]:
                gallery.append((n, emb[n][i]))
        gal_names = np.array([g[0] for g in gallery])
        gal_mat = np.stack([g[1] for g in gallery])
        gal_mat = gal_mat / (np.linalg.norm(gal_mat, axis=1, keepdims=True) + 1e-12)
        for qn, qv in queries:
            qv = qv / (np.linalg.norm(qv) + 1e-12)
            sims = gal_mat @ qv
            top = gal_names[int(sims.argmax())]
            per[qn][1] += 1; total_q += 1
            if top == qn:
                per[qn][0] += 1; total_hit += 1
    print(f"\n=== 留一法 top-1（{leave_out}留出, 5轮平均，仅库龟）===")
    print(f"总体: {total_hit}/{total_q} = {total_hit/total_q:.1%}")
    for n in lib_names:
        h, t = per[n]
        tag = " ★难分" if n in HARD_TURTLES else ""
        print(f"  {n}: {h}/{t} = {h/t:.0%}{tag}")

    # 黄缘拒识测试：黄缘 crop 当查询，top1 应是 other（或库龟余弦低），不该认成库龟
    ym = [c for c in crops_by_name.get(OTHER_LABEL, [])]  # other 含黄缘等
    if ym:
        ym_emb = embed_all(model, {OTHER_LABEL: ym}, [OTHER_LABEL])[OTHER_LABEL]
        # 用库龟 gallery 测黄缘：top1 若是库龟且余弦高 = 错认（拒识失败）
        lib_gallery = [(n, v) for n in lib_names for v in emb[n]]
        gal_names = np.array([g[0] for g in lib_gallery])
        gal_mat = np.stack([g[1] for g in lib_gallery])
        gal_mat = gal_mat / (np.linalg.norm(gal_mat, axis=1, keepdims=True) + 1e-12)
        mis = 0
        for qv in ym_emb:
            qn = qv / (np.linalg.norm(qv) + 1e-12)
            sims = gal_mat @ qn
            idx = int(sims.argmax())
            if gal_names[idx] != OTHER_LABEL and float(sims[idx]) > 0.5:
                mis += 1   # 被错认成库龟
        print(f"\n=== 非库龟拒识测试（{len(ym_emb)} 张 other crop，含黄缘）===")
        print(f"  被错认成库龟(top1库龟且>0.5): {mis}/{len(ym_emb)} = {mis/len(ym_emb):.0%}（越低越好）")
    return total_hit / total_q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--leave-out", type=int, default=3)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="小epoch试跑验证链路")
    ap.add_argument("--pseudo", action="store_true",
                    help="域对齐：用现有骨干在同框帧收集伪标签 crop 补进训练（缓解跨域衰减）")
    a = ap.parse_args()

    from ultralytics import YOLO
    det = YOLO(DET_WEIGHTS)

    if a.smoke:
        a.epochs = 2
        print("=== SMOKE 模式: 2 epoch 验证链路 ===")

    print("收集训练 crops（检测裁背甲）...")
    crops = collect_crops(det)
    if a.pseudo and BACKBONE_PATH.exists():
        print("\n域对齐：收集同框帧伪标签（高置信+颜色通过的 crop 补进训练）...")
        pseudo = collect_pseudo_labels(det, crops)
        for n, cs in pseudo.items():
            crops.setdefault(n, []).extend(cs)
    total = sum(len(v) for v in crops.values())
    print(f"\n共 {total} crops / {len(crops)} 个体")
    if total == 0:
        print("无数据，退出"); return

    if a.eval_only:
        names = sorted(crops.keys())
        model = TurtleEmbedder(n_classes=len(names))
        sd = torch.load(BACKBONE_PATH, map_location="cpu")
        model.load_state_dict(sd["state_dict"])
        evaluate(model, crops, names, a.leave_out)
        return

    model, names = train(crops, epochs=a.epochs)
    evaluate(model, crops, names, a.leave_out)


if __name__ == "__main__":
    main()
