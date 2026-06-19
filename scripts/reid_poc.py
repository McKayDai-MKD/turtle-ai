# scripts/reid_poc.py
"""re-ID POC：在 FriesianCattle2015（牛，40 个体）上证「度量学习微调能否修好个体识别」。
不依赖海龟数据（Kaggle 墙），证方法可行即强暗示海龟也行。

阶段:
  baseline   — 冻结 CLIP(ViT-B-32) 抽特征 + 个体识别基线(同/异个体余弦 gap + top-1 检索)
  finetune   — 在 CLIP 特征上训 ArcFace 头(train split)，输出学习后嵌入
  compare    — test split 上对比 raw CLIP vs ArcFace 的 top-1 检索/gap

用法:
  python scripts/reid_poc.py baseline
  python scripts/reid_poc.py finetune --epochs 30
  python scripts/reid_poc.py compare
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import math

import numpy as np
import torch
from PIL import Image
import open_clip
from wildlife_datasets.datasets import FriesianCattle2015

DATA_ROOT = "data/reid/friesian2015"
FEATS_CLIP = "data/reid/clip_feats.npy"        # 冻结 CLIP 特征 (377,512)
FEATS_ARC = "data/reid/arc_feats.npy"          # ArcFace 头输出特征
ARC_HEAD = "data/reid/arc_head.pt"


def load_df():
    return FriesianCattle2015(DATA_ROOT).df


def extract_clip(df, batch=32):
    if Path(FEATS_CLIP).exists():
        return np.load(FEATS_CLIP)
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    model.eval()
    paths = df["path"].tolist()
    feats = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            chunk = [preprocess(Image.open(os.path.join(DATA_ROOT, p)).convert("RGB"))
                     for p in paths[i:i + batch]]
            f = model.encode_image(torch.stack(chunk)).cpu().double().numpy()
            feats.append(f)
            print(f"  抽特征 {min(i + batch, len(paths))}/{len(paths)}", flush=True)
    feats = np.concatenate(feats).astype(np.float32)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
    np.save(FEATS_CLIP, feats)
    return feats


def metrics(feats, labels, idx):
    """在 idx 子集上算 top-1 检索(最近邻同个体?) + 同/异个体余弦 gap。"""
    sub = feats[idx]
    lab = labels[idx]
    sim = sub @ sub.T
    np.fill_diagonal(sim, -1.0)
    nn = sim.argmax(1)
    top1 = (lab[nn] == lab).mean()
    same = lab[:, None] == lab[None, :]
    np.fill_diagonal(same, False)
    intra = sim[same]
    inter = sim[~same]
    rng = np.random.default_rng(0)
    if len(intra) > 4000:
        intra = intra[rng.choice(len(intra), 4000, replace=False)]
    if len(inter) > 20000:
        inter = inter[rng.choice(len(inter), 20000, replace=False)]
    return {
        "n": len(idx), "top1": float(top1),
        "intra": float(np.mean(intra)), "inter": float(np.mean(inter)),
        "gap": float(np.mean(intra) - np.mean(inter)),
    }


def label_index(labels):
    uniq = {lab: i for i, lab in enumerate(sorted(set(labels.tolist())))}
    return np.array([uniq[l] for l in labels]), len(uniq)


def custom_split(labels, frac=0.75, seed=0):
    """分层 75/25 切分：每只个体 frac 进 train、其余 test；每只两边都尽量≥1。"""
    rng = np.random.default_rng(seed)
    train = np.zeros(len(labels), dtype=bool)
    for lab in np.unique(labels):
        idx = np.where(labels == lab)[0]
        rng.shuffle(idx)
        k = max(1, min(len(idx) - 1, int(round(len(idx) * frac))))
        train[idx[:k]] = True
    return train


def stage_baseline():
    df = load_df()
    feats = extract_clip(df)
    labels = df["identity"].to_numpy()
    tr = custom_split(labels)
    print(f"=== 基线：冻结 CLIP ViT-B-32（{len(df)} 图 / {df['identity'].nunique()} 个体，75/25 分层切分）===")
    for name, mask in [("train", tr), ("test", ~tr)]:
        m = metrics(feats, labels, np.where(mask)[0])
        print(f"  [{name}] n={m['n']:>3}  top-1 检索={m['top1']:.3f}  "
              f"同个体={m['intra']:.3f} 异个体={m['inter']:.3f} gap={m['gap']:.3f}")


class ArcFaceHead(torch.nn.Module):
    """冻结特征(512)→投影嵌入(256)；ArcFace 分类头(n_classes×256)施角度间隔。
    训练: forward(x,labels) 返回带间隔的 n_classes logits；推理: forward(x) 返回 256 维嵌入。"""
    def __init__(self, in_dim, embed_dim, n_classes, s=30.0, m=0.50):
        super().__init__()
        self.proj = torch.nn.Linear(in_dim, embed_dim)
        self.weight = torch.nn.Parameter(torch.nn.functional.normalize(
            torch.randn(n_classes, embed_dim), dim=1))
        self.s, self.m = s, m
        self.cos_m, self.sin_m = math.cos(m), math.sin(m)
        self.ce = torch.nn.CrossEntropyLoss()

    def embed(self, x):
        return torch.nn.functional.normalize(self.proj(x), dim=1)

    def forward(self, x, labels=None):
        e = self.embed(x)
        w = torch.nn.functional.normalize(self.weight, dim=1)
        cos = e @ w.T                                    # (B, n_classes)
        if labels is None:
            return e                                     # 推理：256 维嵌入
        onehot = torch.nn.functional.one_hot(labels, cos.size(1)).float()
        cos_t = cos.gather(1, labels[:, None]).squeeze(1).clamp(-1 + 1e-7, 1 - 1e-7)
        sin_t = (1 - cos_t ** 2).sqrt()
        cos_mt = cos_t * self.cos_m - sin_t * self.sin_m
        cos = cos + onehot * (cos_mt - cos_t).unsqueeze(1)
        return self.s * cos


def stage_finetune(epochs=30, dim=256, lr=1e-3, bs=64):
    df = load_df()
    feats = torch.from_numpy(extract_clip(df)).float()
    labels, n_cls = label_index(df["identity"].to_numpy())
    labels = torch.from_numpy(labels).long()
    tr = torch.from_numpy(np.where(custom_split(df["identity"].to_numpy()))[0])

    head = ArcFaceHead(feats.shape[1], dim, n_cls)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    for ep in range(epochs):
        perm = tr[torch.randperm(len(tr))]
        tot = 0.0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            logits = head(feats[b], labels[b])
            loss = head.ce(logits, labels[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"  epoch {ep:>2}  loss {tot/len(perm):.3f}")
    torch.save(head.state_dict(), ARC_HEAD)

    head.eval()
    with torch.no_grad():
        out = []
        for i in range(0, len(feats), 128):
            out.append(head(feats[i:i + 128]).numpy())
    np.save(FEATS_ARC, np.concatenate(out).astype(np.float32))
    print(f"已训 ArcFace 头({feats.shape[1]}→{dim}, {n_cls} 类, {epochs} ep)，特征存 {FEATS_ARC}")


def stage_compare():
    df = load_df()
    labels = df["identity"].to_numpy()
    te = np.where(~custom_split(labels))[0]
    clipf = np.load(FEATS_CLIP)
    print("=== 对比（test split 上）===")
    print(f"  [raw CLIP]  {metrics(clipf, labels, te)}")
    if Path(FEATS_ARC).exists():
        arcf = np.load(FEATS_ARC)
        m = metrics(arcf, labels, te)
        print(f"  [ArcFace]   n={m['n']} top-1={m['top1']:.3f} 同={m['intra']:.3f} 异={m['inter']:.3f} gap={m['gap']:.3f}")
        bc = metrics(clipf, labels, te)
        print(f"  → top-1 提升: {bc['top1']:.3f} → {m['top1']:.3f} "
              f"(+{(m['top1']-bc['top1'])*100:.1f}pp)；gap: {bc['gap']:.3f} → {m['gap']:.3f}")
    else:
        print("  (先跑 finetune)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["baseline", "finetune", "compare"])
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    {"baseline": stage_baseline, "finetune": lambda: stage_finetune(a.epochs),
     "compare": stage_compare}[a.stage]()


if __name__ == "__main__":
    main()
