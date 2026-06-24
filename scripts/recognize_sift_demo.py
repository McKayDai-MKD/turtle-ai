# scripts/recognize_sift_demo.py
"""生成【WIRED SIFT 路径】的认龟标注可视化图。
register 4 龄(训练图,带 sift, 0.75 切分同 eval) → recognize 留出图 via sift.match_sift
→ 画粗框+大字+缩放存图。绿=认对, 黄=unknown(诚实拒认), 红=认错。
用法: python scripts/recognize_sift_demo.py
"""
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import cv2

from turtle_ai.config import SIFT_MIN_INLIERS
from turtle_ai.detector import TurtleDetector
from turtle_ai.embedder import CarapaceEmbedder
from turtle_ai.sift import SIFTExtractor, match_sift
from turtle_ai.pool import Pool
from turtle_ai.registry import Registry

PHOTOS = Path("/home/mckay/turtle-service/docs/photos")
DB = "data/reid/sift_demo.sqlite"
OUT = Path("data/recognize_sift_demo")


def split(frac=0.75, seed=0):
    random.seed(seed)
    tr, te = {}, {}
    for d in sorted(p for p in PHOTOS.iterdir() if p.is_dir()):
        imgs = sorted(d.glob("*.jpg")) + sorted(d.glob("*.JPG"))
        random.shuffle(imgs)
        k = max(1, int(round(len(imgs) * frac)))
        tr[d.name], te[d.name] = imgs[:k], imgs[k:]
    return tr, te


def annotate(img_path, pred, score, box, true_name, out_path):
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    sc = h / 1000.0
    x1, y1, x2, y2 = box
    thick = max(4, int(6 * sc))
    if pred is None:
        color, label = (40, 200, 255), f"unknown (真:{true_name})"               # 黄
    elif pred == true_name:
        color, label = (0, 255, 0), f"{pred}  inliers={int(score)}  OK (真:{true_name})"   # 绿
    else:
        color, label = (0, 0, 255), f"{pred}  inliers={int(score)}  X (真:{true_name})"    # 红
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
    cv2.putText(img, label, (x1, max(40, y1 - int(20 * sc))),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5 * sc, color, max(3, int(5 * sc)))
    cv2.imwrite(str(out_path), cv2.resize(img, (w // 3, h // 3)))


def main():
    det, emb, loc = TurtleDetector(), CarapaceEmbedder(), SIFTExtractor()
    print(f"detector: {det.backend}")
    tr, te = split()
    OUT.mkdir(parents=True, exist_ok=True)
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
        named_sift = pool.named_sift()
        for name, imgs in te.items():
            img = imgs[0]                                   # 每龟第 1 张留出图
            ds = det.detect(str(img))
            if not ds:
                print(f"{name}: 未检出"); continue
            d = max(ds, key=lambda x: x.conf)
            pts, des = loc.extract(d)
            r = match_sift(pts, des, named_sift, SIFT_MIN_INLIERS)
            out = OUT / f"{name}_pred-{r.name}.jpg"
            annotate(img, r.name, r.score, d.box, name, out)
            tag = "OK" if r.name == name else ("?" if r.name is None else "X")
            print(f"  [{tag}] {name} -> {r.name}  inliers={r.score:.0f}  | {out.name}")


if __name__ == "__main__":
    main()
