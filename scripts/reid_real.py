# scripts/reid_real.py
"""真实海龟个体识别验证：对 docs/photos/<龟>/ 下的实拍图测个体识别。
绕过失败的零样本检测（用中心裁剪取背甲），直接 CLIP 嵌入 → ArcFace 微调 → 对比。

用法: python scripts/reid_real.py [--photos /path/to/docs/photos]
需 open_clip（已在主依赖）。特征缓存到 data/reid/real_*.npy。
"""
import argparse
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import open_clip

DEFAULT_PHOTOS = "/home/mckay/turtle-service/docs/photos"
FEATS = "data/reid/real_clip.npy"
LABELS = "data/reid/real_labels.npy"


def center_crop_square(img, frac=0.85):
    w, h = img.size
    s = int(min(w, h) * frac)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def extract_features(photos):
    if Path(FEATS).exists() and Path(LABELS).exists():
        return np.load(FEATS), np.load(LABELS)
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    model.eval()
    tensors, labels = [], []
    for d in sorted(p for p in photos.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.jpg")) + sorted(d.glob("*.JPG")):
            im = center_crop_square(Image.open(f).convert("RGB"))
            tensors.append(preprocess(im))
            labels.append(d.name)
    feats = []
    with torch.no_grad():
        for i in range(0, len(tensors), 16):
            feats.append(model.encode_image(torch.stack(tensors[i:i + 16])).cpu().double().numpy())
    feats = np.concatenate(feats).astype(np.float32)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
    np.save(FEATS, feats); np.save(LABELS, np.array(labels))
    return feats, np.array(labels)


def stratified_split(labels, frac=0.75, seed=0):
    rng = np.random.default_rng(seed)
    tr = np.zeros(len(labels), dtype=bool)
    for lab in np.unique(labels):
        idx = np.where(labels == lab)[0]
        rng.shuffle(idx)
        k = max(1, min(len(idx) - 1, int(round(len(idx) * frac))))
        tr[idx[:k]] = True
    return tr


def within_top1(feats, labels, idx):
    s = feats[idx] @ feats[idx].T
    np.fill_diagonal(s, -1)
    nn = s.argmax(1)
    return float((labels[idx][nn] == labels[idx]).mean())


def gallery_query(feats, labels, tr, te):
    g, gl = feats[tr], labels[tr]
    q, ql = feats[te], labels[te]
    nn = (q @ g.T).argmax(1)
    return float((gl[nn] == ql).mean())


class ArcFaceHead(nn.Module):
    def __init__(self, in_d, emb_d, n, s=30.0, m=0.5):
        super().__init__()
        self.proj = nn.Linear(in_d, emb_d)
        self.weight = nn.Parameter(F.normalize(torch.randn(n, emb_d), dim=1))
        self.s, self.m = s, m
        self.cos_m, self.sin_m = math.cos(m), math.sin(m)
        self.ce = nn.CrossEntropyLoss()

    def embed(self, x):
        return F.normalize(self.proj(x), dim=1)

    def forward(self, x, labels=None):
        e = self.embed(x)
        w = F.normalize(self.weight, dim=1)
        cos = e @ w.T
        if labels is None:
            return e
        oh = F.one_hot(labels, cos.size(1)).float()
        ct = cos.gather(1, labels[:, None]).squeeze(1).clamp(-1 + 1e-7, 1 - 1e-7)
        st = (1 - ct ** 2).sqrt()
        cmt = ct * self.cos_m - st * self.sin_m
        return self.s * (cos + oh * (cmt - ct).unsqueeze(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default=DEFAULT_PHOTOS)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=200)
    a = ap.parse_args()
    feats_np, labs = extract_features(Path(a.photos))
    uniq = {n: i for i, n in enumerate(sorted(set(labs.tolist())))}
    labels = np.array([uniq[n] for n in labs])
    n_cls = len(uniq)
    feats = torch.from_numpy(feats_np).float()
    tr = stratified_split(labels)
    te = ~tr
    print(f"=== {n_cls} 龟 / {len(labels)} 图，75/25 切分：train {tr.sum()} / test {te.sum()} ===")
    print(f"raw CLIP   test内top-1={within_top1(feats_np, labels, np.where(te)[0]):.3f}  "
          f"gallery→query={gallery_query(feats_np, labels, tr, te):.3f}")

    head = ArcFaceHead(feats.shape[1], a.embed_dim, n_cls)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    tridx = torch.from_numpy(np.where(tr)[0])
    labt = torch.from_numpy(labels).long()
    for ep in range(a.epochs):
        perm = tridx[torch.randperm(len(tridx))]
        tot = 0.0
        for i in range(0, len(perm), 16):
            b = perm[i:i + 16]
            loss = head.ce(head(feats[b], labt[b]), labt[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        if ep % 40 == 0:
            print(f"  ep{ep} loss {tot / len(perm):.3f}")
    head.eval()
    with torch.no_grad():
        arc = np.concatenate([head.embed(feats[i:i + 32]).numpy()
                              for i in range(0, len(feats), 32)]).astype(np.float32)
    s = arc @ arc.T
    same = labels[:, None] == labels[None, :]
    np.fill_diagonal(s, -1); np.fill_diagonal(same, False)
    intra, inter = s[same].mean(), s[~same].mean()
    print(f"ArcFace    test内top-1={within_top1(arc, labels, np.where(te)[0]):.3f}  "
          f"gallery→query={gallery_query(arc, labels, tr, te):.3f}")
    print(f"ArcFace gap: 同={intra:.3f} 异={inter:.3f} gap={intra - inter:.3f}")


if __name__ == "__main__":
    main()
