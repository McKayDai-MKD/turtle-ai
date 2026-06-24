# scripts/e2e_sift_eval.py
"""端到端评估【接进本体的 SIFT 认龟路径】在真实 4 龄/77 张上的效果。
register(训练图, 带 sift) → recognize(留出图) 走 sift.SIFTExtractor + sift.match_sift
（与 cli/pipeline 同路径，检测器 crop 排除背景）。对照 CLIP 84% / SIFT-POC 89.5%。
用法: python scripts/e2e_sift_eval.py
"""
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

PHOTOS = Path("/home/mckay/turtle-service/docs/photos")
DB = "data/reid/sift_eval.sqlite"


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
    from turtle_ai.config import MATCH_THRESHOLD, SIFT_MIN_INLIERS
    from turtle_ai.detector import TurtleDetector
    from turtle_ai.embedder import CarapaceEmbedder
    from turtle_ai.sift import SIFTExtractor, match_sift
    from turtle_ai.matcher import match
    from turtle_ai.pool import Pool
    from turtle_ai.registry import Registry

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
            print(f"  register {name}: {len(vecs)}")
        named = pool.named_vectors()                 # CLIP gallery
        named_sift = pool.named_sift()               # SIFT gallery
        print(f"SIFT gallery: {{ {', '.join(f'{k}:{len(v)}' for k,v in named_sift.items())} }}")

        s_correct = s_wrong = s_unk = s_nodet = 0
        c_correct = c_wrong = c_nodet = 0
        w_correct = w_wrong = 0
        total = 0
        confusions = []
        per = {}   # name -> [s_correct, s_total]
        for name, imgs in te.items():
            per.setdefault(name, [0, 0])
            for img in imgs:
                total += 1
                per[name][1] += 1
                ds = det.detect(str(img))
                if not ds:
                    s_nodet += 1; c_nodet += 1
                    continue
                d = max(ds, key=lambda x: x.conf)
                v = emb.embed(d)
                # CLIP
                rc = match(v, named, MATCH_THRESHOLD)
                if rc.name == name: c_correct += 1
                elif rc.name is None: pass
                else: c_wrong += 1
                # SIFT
                pts, des = loc.extract(d)
                rs = match_sift(pts, des, named_sift, SIFT_MIN_INLIERS)
                if rs.name is None: s_unk += 1
                elif rs.name == name: s_correct += 1; per[name][0] += 1
                else:
                    s_wrong += 1
                    confusions.append(f"{name}→{rs.name}({rs.score:.0f})")
                # wired = SIFT 优先, 不中回退 CLIP
                wn = rs.name if rs.name else rc.name
                if wn == name: w_correct += 1
                elif wn is not None: w_wrong += 1

    det_ok = total - s_nodet
    print(f"\n=== 端到端 WIRED SIFT 评估（{total} 测试图，检测召回 {det_ok}/{total}={det_ok/total:.0%}）===")
    print(f"[raw CLIP]          认对 {c_correct}/{total} = {c_correct/total:.1%}  错认 {c_wrong/total:.0%}")
    print(f"[SIFT 单独]         认对 {s_correct}/{total} = {s_correct/total:.1%}  "
          f"错认 {s_wrong/total:.0%}  unknown {s_unk/total:.0%}")
    print(f"[WIRED SIFT+回退]   认对 {w_correct}/{total} = {w_correct/total:.1%}  错认 {w_wrong/total:.0%}")
    print(f"  (对照：POC 中心裁剪 SIFT 89.5%、CLIP+ArcFace 84%)")
    print("\n各龟 SIFT 认对率:")
    for n, (hit, n_tot) in per.items():
        print(f"  {n}: {hit}/{n_tot}")
    if confusions:
        print("\nSIFT 错认:", "; ".join(confusions))


if __name__ == "__main__":
    main()
