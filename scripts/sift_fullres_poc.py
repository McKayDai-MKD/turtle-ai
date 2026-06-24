# scripts/sift_fullres_poc.py
"""全分辨率 SIFT 局部描述子 POC：榨干 4096×3072 原图里被降采样丢掉的细纹理。
之前 CLIP(224)/斑点(320)/VLM(768) 都把图缩小了；这里保留全尺寸跑 SIFT，
FLANN+Lowe+RANSAC 数几何一致内点 = 相似度。同 reid_real 协议，直接对比 84%。

用法: python scripts/sift_fullres_poc.py [--photos /path/to/docs/photos]
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import cv2
import numpy as np

DEFAULT_PHOTOS = "/home/mckay/turtle-service/docs/photos"
CLIP_FEATS = "data/reid/real_clip.npy"
CLIP_LABELS = "data/reid/real_labels.npy"
CROP_FRAC = 0.85
MIN_KP = 8
LOWE = 0.75          # 比值测试阈值
RANSAC_T = 5.0       # 像素
MAX_NFEAT = 4000
MIN_INLIERS = 12     # 低于此视为不匹配(unknown)

_FLANN = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))


def iter_images(photos):
    for d in sorted(p for p in photos.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.jpg")) + sorted(d.glob("*.JPG")):
            yield d.name, f


def center_crop_square(img, frac=CROP_FRAC):
    h, w = img.shape[:2]
    s = int(min(w, h) * frac)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def sift_desc(bgr):
    """全尺寸中心裁剪 → 灰度+CLAHE(减反光) → SIFT。返回 (pts[N,2], des[N,128])。"""
    crop = center_crop_square(bgr)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    kp, des = cv2.SIFT_create(nfeatures=MAX_NFEAT).detectAndCompute(gray, None)
    if des is None:
        return None, None
    pts = np.float32([k.pt for k in kp])
    return pts, des


def match_inliers(pts_a, des_a, pts_b, des_b):
    """两图内点数（几何一致匹配）。"""
    if des_a is None or des_b is None or len(des_a) < MIN_KP or len(des_b) < MIN_KP:
        return 0
    try:
        raw = _FLANN.knnMatch(des_a, des_b, k=2)
    except cv2.error:
        return 0
    good = [m for m, n in (p for p in raw if len(p) == 2) if m.distance < LOWE * n.distance]
    if len(good) < 8:                       # 不足做单应，直接用 good 数
        return len(good)
    src = np.float32([pts_a[m.queryIdx] for m in good]).reshape(-1, 1, 2)
    dst = np.float32([pts_b[m.trainIdx] for m in good]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_T)
    return int(mask.sum()) if mask is not None else 0


def stratified_split(labels, frac=0.75, seed=0):
    rng = np.random.default_rng(seed)
    tr = np.zeros(len(labels), dtype=bool)
    for lab in np.unique(labels):
        idx = np.where(labels == lab)[0]
        rng.shuffle(idx)
        k = max(1, min(len(idx) - 1, int(round(len(idx) * frac))))
        tr[idx[:k]] = True
    return tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default=DEFAULT_PHOTOS)
    a = ap.parse_args()
    photos = Path(a.photos)

    # 1) 全分辨率提 SIFT
    pts_all, des_all, labs = [], [], []
    t0 = time.time()
    for name, f in iter_images(photos):
        bgr = cv2.imread(str(f))
        if bgr is None:
            continue
        pts, des = sift_desc(bgr)
        pts_all.append(pts); des_all.append(des); labs.append(name)
    labs = np.array(labs)
    uniq = sorted(set(labs.tolist()))
    nidx = {n: i for i, n in enumerate(uniq)}
    labels = np.array([nidx[n] for n in labs])
    print(f"=== SIFT 全分辨率 POC：{len(uniq)} 龟 / {len(labs)} 图（提特征 {time.time()-t0:.0f}s）===")
    for n in uniq:
        m = labels == nidx[n]
        kps = [len(des_all[i]) for i in np.where(m)[0] if des_all[i] is not None]
        print(f"  {n}: 关键点 均值 {np.mean(kps):.0f} (范围 {min(kps)}-{max(kps)})")

    # 2) 全 NxN 内点矩阵
    t0 = time.time()
    N = len(labs)
    M = np.zeros((N, N), dtype=np.int32)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            if des_all[i] is None or des_all[j] is None:
                continue
            M[i, j] = match_inliers(pts_all[i], des_all[i], pts_all[j], des_all[j])
    print(f"（配对内点矩阵 {N}x{N} 耗时 {time.time()-t0:.0f}s）")

    tr = stratified_split(labels); te = ~tr
    same = labels[:, None] == labels[None, :]

    def top1(choose):
        gi = np.where(tr)[0]
        correct = 0
        for q in np.where(te)[0]:
            g = max(gi, key=lambda x: M[q, x])
            correct += labels[g] == labels[q]
        return correct / int(te.sum())

    # gallery→query top-1（带 unknown：最高内点 < MIN_INLIERS 算未识别）
    gi = np.where(tr)[0]
    correct = wrong = unk = 0
    for q in np.where(te)[0]:
        g = max(gi, key=lambda x: M[q, x])
        if M[q, g] < MIN_INLIERS:
            unk += 1
        elif labels[g] == labels[q]:
            correct += 1
        else:
            wrong += 1
    tot = int(te.sum())

    intra = M[same & (np.arange(N)[:, None] != np.arange(N))].mean()
    inter = M[~same].mean()
    print(f"\n[SIFT 全分辨率]")
    print(f"  gallery→query top-1(无unknown) = {top1(None):.1%}")
    print(f"  gallery→query(阈值{MIN_INLIERS}) 认对 {correct}/{tot}={correct/tot:.0%} "
          f"错认 {wrong/tot:.0%} unknown {unk/tot:.0%}")
    print(f"  内点数 同个体={intra:.0f} 异个体={inter:.0f} gap={intra-inter:.0f}")

    # C↔D / B↔D 细看
    def pair_avg(n1, n2):
        i1 = np.where(labels == nidx[n1])[0]; i2 = np.where(labels == nidx[n2])[0]
        vals = [M[i, j] for i in i1 for j in i2 if i != j]
        return np.mean(vals) if vals else float("nan")
    print("\n=== 混淆对内点数细看（高=像）===")
    for n in uniq:
        print(f"  {n}-{n} 同个体均内点 {pair_avg(n, n):.0f}")
    for n1, n2 in [("龟C", "龟D"), ("龟B", "龟D")]:
        print(f"  {n1}-{n2} 异个体均内点 {pair_avg(n1, n2):.0f}")

    # 融合 CLIP
    if Path(CLIP_FEATS).exists() and Path(CLIP_LABELS).exists():
        feats = np.load(CLIP_FEATS); cl = np.load(CLIP_LABELS)
        if list(cl) == list(labs):
            clip_cos = feats @ feats.T
            def norm(X):
                lo, hi = X[~same].min(), X[same & ~np.eye(N, dtype=bool)].max()
                return (X - lo) / (hi - lo + 1e-9)
            print(f"\n[raw CLIP] gallery→query = "
                  f"{sum(labels[max(np.where(tr)[0], key=lambda x: clip_cos[q,x])]==labels[q] for q in np.where(te)[0])/int(te.sum()):.1%}")
            for alpha in (0.5, 0.7):
                fused = alpha * norm(clip_cos.copy()) + (1 - alpha) * norm(M.astype(np.float64))
                acc = sum(labels[max(np.where(tr)[0], key=lambda x: fused[q, x])]==labels[q]
                          for q in np.where(te)[0]) / int(te.sum())
                print(f"[融合 CLIP{alpha:.1f}+SIFT] gallery→query = {acc:.1%}")
        else:
            print("\n(CLIP 缓存标签顺序不一致，跳过融合)")
    else:
        print("\n(无 CLIP 缓存，跳过融合)")


if __name__ == "__main__":
    main()
