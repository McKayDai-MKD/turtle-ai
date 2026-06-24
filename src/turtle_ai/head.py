# src/turtle_ai/head.py
"""ArcFace 度量学习头：在冻结 CLIP 特征(512)上训，投影到判别空间(128)。
把 raw CLIP 余弦匹配升级为判别匹配（个体识别 v1.2）。

matcher 保持纯 numpy——本模块负责 match 前的投影。
存储仍存 raw CLIP(512)；head 是「匹配时的投影器」，可随时重训。"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import VEC_DIM


class ArcFaceHead(nn.Module):
    """512→embed_dim 投影 + n_classes 角度间隔分类。embed() 返回归一化嵌入做 re-ID。"""

    def __init__(self, n_classes, in_dim=VEC_DIM, embed_dim=128, s=30.0, m=0.50):
        super().__init__()
        self.proj = nn.Linear(in_dim, embed_dim)
        self.weight = nn.Parameter(F.normalize(torch.randn(n_classes, embed_dim), dim=1))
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


def train_head(named, embed_dim=128, epochs=200, lr=1e-3, seed=0):
    """named: {name: matrix[N,512]} raw CLIP。在全部注册向量上训 ArcFace 头。"""
    torch.manual_seed(seed)
    names = list(named.keys())
    X, y = [], []
    for i, n in enumerate(names):
        X.append(np.asarray(named[n], dtype=np.float32))
        y += [i] * len(named[n])
    X = torch.from_numpy(np.vstack(X)).float()
    y = torch.from_numpy(np.array(y)).long()
    head = ArcFaceHead(n_classes=len(names), embed_dim=embed_dim)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    for _ in range(epochs):
        for b in range(0, len(X), 16):
            idx = torch.randperm(len(X))[b:b + 16]
            loss = head.ce(head(X[idx], y[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return head


def project(vecs, head):
    """numpy [N,512] 或 [512] → 归一化嵌入 numpy（match 前投影）。"""
    single = np.ndim(vecs) == 1
    x = torch.from_numpy(np.atleast_2d(np.asarray(vecs, dtype=np.float32))).float()
    with torch.no_grad():
        out = head.embed(x).numpy()
    return out[0] if single else out


def save_head(head, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), path)


def load_head(path):
    """从存档推断维度载入（weight 形状=[n_classes,embed_dim]，proj.weight=[embed_dim,in_dim]）。"""
    sd = torch.load(path, map_location="cpu")
    n_classes, embed_dim = sd["weight"].shape
    in_dim = sd["proj.weight"].shape[1]
    head = ArcFaceHead(in_dim=in_dim, embed_dim=embed_dim, n_classes=n_classes)
    head.load_state_dict(sd)
    head.eval()
    return head
