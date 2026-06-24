# scripts/cascade_spike.py
"""Phase-0 spike：CLIP(ArcFace)-prefilter → SIFT-only-for-ties 级联，在 4 龄 eval 上量化
精度 / SIFT 触发率 / 延迟。回答"本地 no-AVX2 能不能扛 B2B API"。
关键风险：CLIP 可能"自信地错"（C↔D），那时级联会不调 SIFT 直接错——本脚本专门量这个。
用法: python scripts/cascade_spike.py
"""
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np

from turtle_ai.config import SIFT_MIN_INLIERS
from turtle_ai.detector import TurtleDetector
from turtle_ai.embedder import CarapaceEmbedder
from turtle_ai.sift import SIFTExtractor, match_sift
from turtle_ai.head import train_head, project
from turtle_ai.pool import Pool
from turtle_ai.registry import Registry

PHOTOS = Path("/home/mckay/turtle-service/docs/photos")
DB = "data/reid/cascade_spike.sqlite"


def split(frac=0.75, seed=0):
    random.seed(seed)
    tr, te = {}, {}
    for d in sorted(p for p in PHOTOS.iterdir() if p.is_dir()):
        imgs = sorted(d.glob("*.jpg")) + sorted(d.glob("*.JPG"))
        random.shuffle(imgs)
        k = max(1, int(round(len(imgs) * frac)))
        tr[d.name], te[d.name] = imgs[:k], imgs[k:]
    return tr, te


def main():
    det, emb, loc = TurtleDetector(), CarapaceEmbedder(), SIFTExtractor()
    print(f"detector: {det.backend}")
    tr, te = split()
    Path(DB).unlink(missing_ok=True)
    with Pool(DB) as pool:
        reg = Registry(pool)
        for name, imgs in tr.items():
            vecs, sifts = [], []
            for img in imgs:
                ds = det.detect(str(img))
                if not ds:
                    continue
                d = max(ds, key=lambda x: x.conf)
                vecs.append(emb.embed(d)); sifts.append(loc.extract(d))
            if vecs:
                reg.register(name, vecs, sifts=sifts, replace=True)
        named = pool.named_vectors()
        named_sift = pool.named_sift()
        head = train_head(named) if len(named) >= 2 else None
        named_arc = ({n: project(np.asarray(m), head) for n, m in named.items()}
                     if head else named)

        rows = []          # (true, top1_name, top1_score, margin, sift_name)
        t_clip = t_sift = 0.0
        for name, imgs in te.items():
            for img in imgs:
                ds = det.detect(str(img))
                if not ds:
                    continue
                d = max(ds, key=lambda x: x.conf)
                v = emb.embed(d)
                v_arc = project(v, head) if head else v
                t0 = time.time()
                ranked = sorted(((n, float((m @ v_arc).max())) for n, m in named_arc.items()),
                                key=lambda x: -x[1])
                t_clip += time.time() - t0
                top1, top2 = ranked[0], ranked[1]
                t0 = time.time()
                pts, des = loc.extract(d)
                rs = match_sift(pts, des, named_sift, SIFT_MIN_INLIERS)
                t_sift += time.time() - t0
                rows.append((name, top1[0], top1[1], top1[1] - top2[1], rs.name))

    n = len(rows)
    arc_only = sum(1 for r in rows if r[1] == r[0])
    sift_only = sum(1 for r in rows if r[4] == r[0])
    print(f"\n=== {n} 测试图 ===")
    print(f"ArcFace-only : {arc_only}/{n} = {arc_only/n:.1%}")
    print(f"SIFT-only    : {sift_only}/{n} = {sift_only/n:.1%}  (基准)")

    print("\n=== 级联策略网格（τ=ArcFace 阈值, δ=top1-top2 margin）===")
    print(f"{'τ':>4} {'δ':>5} | {'精度':>6} {'SIFT触发':>9} {'CLIP自信但错':>12} {'均延迟':>8}")
    best = None
    for tau in [0.2, 0.3, 0.4, 0.5]:
        for delta in [0.0, 0.05, 0.10, 0.20]:
            correct = triggered = conf_wrong = 0
            for true, t1n, t1s, margin, sname in rows:
                if t1s >= tau and margin >= delta:
                    ans = t1n
                    if ans != true:
                        conf_wrong += 1
                else:
                    ans = sname; triggered += 1
                correct += (ans == true)
            acc = correct / n
            trig = triggered / n
            avg_lat = t_clip / n + trig * t_sift / n
            print(f"{tau:>4} {delta:>5.2f} | {acc:>6.1%} {trig:>8.0%} {conf_wrong:>12} {avg_lat*1000:>6.0f}ms")
            if best is None or (acc, -trig) > (best[0], -best[1]):
                best = (acc, trig, tau, delta, conf_wrong)
    a, trig, tau, delta, cw = best
    print(f"\n最佳级联: τ={tau} δ={delta} → 精度 {a:.1%}, SIFT触发 {trig:.0%}, CLIP自信但错 {cw}")
    print(f"延迟：ArcFace {t_clip/n*1000:.0f}ms/q · SIFT(含抽取) {t_sift/n*1000:.0f}ms/q · "
          f"最佳级联均 ~{t_clip/n*1000 + trig*t_sift/n*1000:.0f}ms/q vs SIFT-总是 {t_sift/n*1000:.0f}ms/q")
    margins = sorted(r[3] for r in rows)
    print(f"margin 分位: min={margins[0]:.3f} 中位={margins[n//2]:.3f} max={margins[-1]:.3f}")


if __name__ == "__main__":
    main()
