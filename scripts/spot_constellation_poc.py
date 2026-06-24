# scripts/spot_constellation_poc.py
"""斑点星座 POC：验证「斑点位置/大小/颜色深浅」能否拉开全局相似个体(龟C↔龟D)。
绕过松框检测（中心裁剪取背甲，同 reid_real.py），不做旋转/紧框的前置工程。

流程：中心裁剪 → LAB → CLAHE 去光照 → SimpleBlobDetector 找暗斑(圆度过滤鳞片缝) →
每斑记(归一化位置, 面积, LAB颜色) → PCA 主轴对齐(匹配时试 180° 翻转) → 最近邻指派评分。
对比 raw CLIP 基线(复用 data/reid/real_clip.npy 缓存) + CLIP×星座融合。

用法: python scripts/spot_constellation_poc.py [--photos /path/to/docs/photos]
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import cv2
import numpy as np

DEFAULT_PHOTOS = "/home/mckay/turtle-service/docs/photos"
CLIP_FEATS = "data/reid/real_clip.npy"
CLIP_LABELS = "data/reid/real_labels.npy"
OUT = Path("data/spot_constellation")
CROP_FRAC = 0.85
RESIZE = 320                  # 重采样到固定尺寸 → 尺度归一
COLOR_SCALE = 60.0            # a/b 通道差到这量级视为「颜色完全不同」
MATCH_RADIUS = 0.18           # 归一化坐标内，质心距离 ≤ 此值才算「同一颗斑」


def iter_images(photos):
    """与 reid_real 完全一致的顺序，保证标签对齐缓存。"""
    for d in sorted(p for p in photos.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.jpg")) + sorted(d.glob("*.JPG")):
            yield d.name, f


def center_crop_square(img, frac=CROP_FRAC):
    h, w = img.shape[:2]
    s = int(min(w, h) * frac)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def detect_spots(bgr):
    """返回 [(xy_norm, area_frac, ab_color), ...]。xy 已中心归一、按主轴缩放。"""
    img = cv2.resize(center_crop_square(bgr), (RESIZE, RESIZE))
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)   # 去光照不均

    area_img = RESIZE * RESIZE
    p = cv2.SimpleBlobDetector_Params()
    p.filterByColor, p.blobColor = True, 0           # 找暗斑
    p.filterByArea = True
    p.minArea, p.maxArea = 0.0008 * area_img, 0.04 * area_img
    p.filterByCircularity, p.minCircularity = True, 0.45   # 滤掉鳞片缝合线(细长)
    p.filterByConvexity, p.minConvexity = True, 0.7
    p.filterByInertia, p.minInertiaRatio = True, 0.3
    det = cv2.SimpleBlobDetector_create(p)
    kps = det.detect(l)
    if len(kps) < 2:
        return [], img, lab

    pts = np.array([[k.pt[0], k.pt[1]] for k in kps], dtype=np.float64)
    sizes = np.array([k.size for k in kps], dtype=np.float64)
    # 每斑平均 a/b 色(深浅/色相)
    ab = np.array([_mean_color(a, b, kp.pt, kp.size) for kp in kps], dtype=np.float64)

    # 平移归一：质心置原点
    pts -= pts.mean(0)
    # 尺度归一：按到质心的 95 分位半径缩放到 ~[-1,1]
    r = np.linalg.norm(pts, axis=1)
    scale = np.percentile(r, 95) + 1e-6
    pts /= scale
    areas = (np.pi * (sizes / 2.0) ** 2) / area_img
    spots = [(pts[i], float(areas[i]), ab[i]) for i in range(len(kps))]
    return spots, img, lab


def _mean_color(a, b, pt, diameter):
    x, y = int(pt[0]), int(pt[1])
    r = max(1, int(diameter / 2))
    h, w = a.shape
    x0, y0 = max(0, x - r), max(0, y - r)
    x1, y1 = min(w, x + r + 1), min(h, y + r + 1)
    return [float(a[y0:y1, x0:x1].mean()), float(b[y0:y1, x0:x1].mean())]


def align(spots):
    """PCA 主轴 → x 轴（旋转归一，消除龟头朝向差异）。"""
    pts = np.array([s[0] for s in spots])
    c = np.cov(pts.T)
    val, vec = np.linalg.eigh(c)
    ang = np.arctan2(vec[1, -1], vec[0, -1])      # 最大特征向量方向
    R = np.array([[np.cos(-ang), -np.sin(-ang)], [np.sin(-ang), np.cos(-ang)]])
    pts2 = pts @ R.T
    return [(pts2[i], spots[i][1], spots[i][2]) for i in range(len(spots))]


def _match_oneway(a, b):
    """贪心最近邻一对一指派，返回(配对数, 颜色吻合累计)。"""
    if not a or not b:
        return 0, 0.0
    used = [False] * len(b)
    matched, csum = 0, 0.0
    for pa, _, ca in a:
        best_j, best_d = -1, 1e9
        for j, (pb, _, cb) in enumerate(b):
            if used[j]:
                continue
            d = np.hypot(*(pa - pb))
            if d < best_d:
                best_d, best_j = d, j
        if best_j >= 0 and best_d <= MATCH_RADIUS:
            used[best_j] = True
            matched += 1
            cb = b[best_j][2]
            cdist = np.hypot(ca[0] - cb[0], ca[1] - cb[1]) / COLOR_SCALE
            csum += max(0.0, 1.0 - cdist)
    return matched, csum


def constellation_score(a, b, use_color=True):
    """[0,1]，越高越像。试 canonical + 180° 翻转取大(PCA 有方向歧义)。"""
    a = align(a) if len(a) >= 2 else a
    b = align(b) if len(b) >= 2 else b
    flips = [b, [(np.array([-p[0][0], p[0][1]]), p[1], p[2]) for p in b]]
    best = 0.0
    base = min(len(a), len(b))
    if base < 1:
        return 0.0
    for bb in flips:
        m, csum = _match_oneway(a, bb)
        geom = m / base
        score = geom * (csum / m) if (use_color and m) else geom
        best = max(best, score if use_color else geom)
    return best


def viz(name, bgr, spots, out):
    img = cv2.resize(center_crop_square(bgr), (RESIZE, RESIZE)).copy()
    for (xy, area, ab) in spots:
        cx, cy = RESIZE // 2 + int(xy[0] * RESIZE / 2.4), RESIZE // 2 + int(xy[1] * RESIZE / 2.4)
        r = max(3, int(np.sqrt(area * RESIZE * RESIZE / np.pi)))
        bgr_color = cv2.cvtColor(np.array([[[200, int(ab[0]), int(ab[1])]]], np.uint8),
                                 cv2.COLOR_LAB2BGR)[0, 0]
        cv2.circle(img, (cx, cy), r, [int(c) for c in bgr_color], 2)
        cv2.circle(img, (cx, cy), 2, (0, 0, 255), -1)
    cv2.putText(img, f"{name}  spots={len(spots)}",
                (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imwrite(str(out), img)


def stratified_split(labels, frac=0.75, seed=0):
    rng = np.random.default_rng(seed)
    tr = np.zeros(len(labels), dtype=bool)
    for lab in np.unique(labels):
        idx = np.where(labels == lab)[0]
        rng.shuffle(idx)
        k = max(1, min(len(idx) - 1, int(round(len(idx) * frac))))
        tr[idx[:k]] = True
    return tr


def topk_accuracy(score_fn, labs, tr, te):
    """gallery(train)→query(test) top-1。score_fn(i,j)=相似度。"""
    gi = np.where(tr)[0]
    correct = 0
    for q in np.where(te)[0]:
        best_j = max(gi, key=lambda g: score_fn(q, g))
        correct += labs[best_j] == labs[q]
    return correct / int(te.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default=DEFAULT_PHOTOS)
    a = ap.parse_args()
    photos = Path(a.photos)
    OUT.mkdir(parents=True, exist_ok=True)

    spots_all, bgrs, labs = [], [], []
    for name, f in iter_images(photos):
        bgr = cv2.imread(str(f))
        if bgr is None:
            continue
        sp, _, _ = detect_spots(bgr)
        spots_all.append(sp); bgrs.append(bgr); labs.append(name)
    labs = np.array(labs)
    uniq = sorted(set(labs.tolist()))
    name_idx = {n: i for i, n in enumerate(uniq)}
    labels = np.array([name_idx[n] for n in labs])
    tr = stratified_split(labels); te = ~tr
    print(f"=== 斑点星座 POC：{len(uniq)} 龟 / {len(labs)} 图，train {tr.sum()} / test {te.sum()} ===")
    for n in uniq:
        m = labels == name_idx[n]
        cnts = [len(spots_all[i]) for i in np.where(m)[0]]
        print(f"  {n}: 斑点数 均值 {np.mean(cnts):.1f} (范围 {min(cnts)}-{max(cnts)})")

    # 可视化（每龟第 1 张）
    for n in uniq:
        i = np.where(labels == name_idx[n])[0][0]
        viz(n, bgrs[i],
            align(spots_all[i]) if len(spots_all[i]) >= 2 else spots_all[i],
            OUT / f"spots_{n}.jpg")

    # 预算各相似度矩阵
    def _mat(use_color):
        M = np.zeros((len(labs), len(labs)))
        for i in range(len(labs)):
            for j in range(i + 1, len(labs)):
                s = constellation_score(spots_all[i], spots_all[j], use_color=use_color)
                M[i, j] = M[j, i] = s
        return M
    Mgeo = _mat(False)
    Mgc = _mat(True)

    same = labels[:, None] == labels[None, :]
    def gap(M):
        np.fill_diagonal(M, -1); np.fill_diagonal(same, False)
        intra, inter = M[same].mean(), M[~same].mean()
        return intra, inter, intra - inter

    print("\n[星座-纯几何]   gallery→query={:.1%}  同={:.3f} 异={:.3f} gap={:.3f}".format(
        topk_accuracy(lambda q, g: Mgeo[q, g], labs, tr, te), *gap(Mgeo.copy())))
    print("[星座-几何+颜色] gallery→query={:.1%}  同={:.3f} 异={:.3f} gap={:.3f}".format(
        topk_accuracy(lambda q, g: Mgc[q, g], labs, tr, te), *gap(Mgc.copy())))

    # C↔D 细看（用几何+颜色）
    def pair_avg(n1, n2):
        i1, i2 = np.where(labels == name_idx[n1])[0], np.where(labels == name_idx[n2])[0]
        vals = [Mgc[i, j] for i in i1 for j in i2 if i != j]
        return np.mean(vals) if vals else float("nan")
    print("\n=== C↔D 细看（星座分，高=像）===")
    for n in uniq:
        print(f"  {n}-{n} 同个体均分 {pair_avg(n, n):.3f}")
    for n1, n2 in [("龟C", "龟D"), ("龟B", "龟D")]:
        if name_idx.get(n1) is not None and name_idx.get(n2) is not None:
            print(f"  {n1}-{n2} 异个体均分 {pair_avg(n1, n2):.3f}")

    # raw CLIP 基线 + 融合（复用缓存）
    if Path(CLIP_FEATS).exists() and Path(CLIP_LABELS).exists():
        feats = np.load(CLIP_FEATS)
        cl = np.load(CLIP_LABELS)
        if list(cl) == list(labs):
            clip_cos = feats @ feats.T
            print("\n[raw CLIP]     gallery→query={:.1%}".format(
                topk_accuracy(lambda q, g: clip_cos[q, g], labs, tr, te)))
            # 融合：各矩阵 min-max 归一到 [0,1] 后加权
            def norm(M):
                lo, hi = M[~same].min(), M[same].max()
                return (M - lo) / (hi - lo + 1e-9)
            for alpha in (0.5, 0.3):
                fused = alpha * norm(clip_cos.copy()) + (1 - alpha) * norm(Mgc.copy())
                print("[融合 CLIP{:.1f}+星座] gallery→query={:.1%}".format(
                    alpha, topk_accuracy(lambda q, g, M=fused: M[q, g], labs, tr, te)))
        else:
            print("\n(缓存标签顺序不一致，跳过 CLIP 对比——重跑 reid_real.py 刷新缓存)")
    else:
        print("\n(无 CLIP 缓存，先跑 reid_real.py 再来对比融合)")

    print(f"\n斑点检测可视化: {OUT}/spots_*.jpg")


if __name__ == "__main__":
    main()
