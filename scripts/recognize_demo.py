# scripts/recognize_demo.py
"""生成识别结果标注图（接通管线：微调检测 + ArcFace 判别匹配）。
register 4 龟(训练图) → recognize 留出图 → 画粗框+大字+缩放存图。
用法: python scripts/recognize_demo.py
"""
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import cv2
import numpy as np

from turtle_ai.config import MATCH_THRESHOLD_ARC
from turtle_ai.detector import TurtleDetector
from turtle_ai.embedder import CarapaceEmbedder
from turtle_ai.head import train_head, project
from turtle_ai.matcher import match
from turtle_ai.pool import Pool
from turtle_ai.registry import Registry

PHOTOS = Path("/home/mckay/turtle-service/docs/photos")
DB = "data/reid/demo.sqlite"
OUT = Path("data/recognize_demo")


def split(frac=0.75, seed=0):
    random.seed(seed)
    tr, te = {}, {}
    for d in sorted(p for p in PHOTOS.iterdir() if p.is_dir()):
        imgs = sorted(d.glob("*.jpg")) + sorted(d.glob("*.JPG"))
        random.shuffle(imgs)
        k = max(1, int(round(len(imgs) * frac)))
        tr[d.name], te[d.name] = imgs[:k], imgs[k:]
    return tr, te


def annotate(img_path, rec, true_name, out_path):
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    sc = h / 1000.0
    x1, y1, x2, y2 = rec["box"]
    thick = max(4, int(6 * sc))
    ok = rec["name"] == true_name
    color = (0, 255, 0) if ok else (0, 0, 255)        # 对=绿, 错=红
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
    label = f"{rec['name']} {rec['score']:.2f}  (真: {true_name} {'OK' if ok else 'WRONG'})"
    cv2.putText(img, label, (x1, max(40, y1 - int(20 * sc))),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0 * sc, color, max(3, int(5 * sc)))
    small = cv2.resize(img, (w // 3, h // 3))         # 缩到 ~1365px 便于看
    cv2.imwrite(str(out_path), small)


def main():
    det, emb = TurtleDetector(), CarapaceEmbedder()
    tr, te = split()
    OUT.mkdir(parents=True, exist_ok=True)
    if Path(DB).exists():
        Path(DB).unlink()
    with Pool(DB) as pool:
        reg = Registry(pool)
        for name, imgs in tr.items():
            vecs = [emb.embed(max(ds, key=lambda x: x.conf))
                    for img in imgs if (ds := det.detect(str(img)))]
            if vecs:
                reg.register(name, vecs, replace=True)
            print(f"register {name}: {len(vecs)}")
        named = pool.named_vectors()
        head = train_head(named) if len(named) >= 2 else None
        named_m = ({n: project(np.asarray(m), head) for n, m in named.items()}
                   if head else named)
        thr = MATCH_THRESHOLD_ARC if head else 0.80
        for name, imgs in te.items():
            img = imgs[0]                               # 每只龟第 1 张留出图
            ds = det.detect(str(img))
            if not ds:
                print(f"{name}: 未检出"); continue
            best = max(ds, key=lambda x: x.conf)
            v = emb.embed(best)
            vm = project(v, head) if head else v
            r = match(vm, named_m, thr)
            out = OUT / f"{name}_pred-{r.name}.jpg"
            annotate(img, {"name": r.name, "score": r.score, "box": best.box}, name, out)
            print(f"{'OK ' if r.name==name else 'WRONG'} {name} → 认成 {r.name} ({r.score:.2f}) | {out}")


if __name__ == "__main__":
    main()
