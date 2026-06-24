# scripts/e2e_real.py
"""端到端闭环验证：微调检测器 + CLIP 匹配，在 4 龟实拍上 register(训练图)→recognize(留出图)。
报告：检测召回、识别准确率、unknown 率。用法: python scripts/e2e_real.py
"""
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

PHOTOS = Path("/home/mckay/turtle-service/docs/photos")
DB = "data/reid/e2e.sqlite"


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
    from turtle_ai.config import MATCH_THRESHOLD
    from turtle_ai.detector import TurtleDetector
    from turtle_ai.embedder import CarapaceEmbedder
    from turtle_ai.matcher import match
    from turtle_ai.pool import Pool
    from turtle_ai.registry import Registry

    det, emb = TurtleDetector(), CarapaceEmbedder()
    print(f"detector backend: {det.backend}")
    tr, te = split()
    if Path(DB).exists():
        Path(DB).unlink()
    correct = wrong = unk = nodet = total = 0
    with Pool(DB) as pool:
        reg = Registry(pool)
        for name, imgs in tr.items():
            vecs = [emb.embed(max(ds, key=lambda x: x.conf))
                    for img in imgs if (ds := det.detect(str(img)))]
            if vecs:
                reg.register(name, vecs, replace=True)
            print(f"  register {name}: {len(vecs)}/{len(imgs)}")
        # 训练 ArcFace 判别嵌入（与 cli.register 一致）
        import numpy as np
        from turtle_ai.head import train_head, project
        from turtle_ai.config import MATCH_THRESHOLD_ARC
        reg_named = pool.named_vectors()
        head = train_head(reg_named) if len(reg_named) >= 2 else None
        named_m = ({n: project(np.asarray(m), head) for n, m in reg_named.items()}
                   if head else reg_named)
        thr = MATCH_THRESHOLD_ARC if head else MATCH_THRESHOLD
        print(f"匹配模式: {'ArcFace 判别(阈值 %.2f)' % thr if head else 'raw CLIP(阈值 %.2f)' % thr}")
        for name, imgs in te.items():
            for img in imgs:
                total += 1
                ds = det.detect(str(img))
                if not ds:
                    nodet += 1
                    continue
                v = emb.embed(max(ds, key=lambda x: x.conf))
                v_m = project(v, head) if head else v
                r = match(v_m, named_m, thr)
                if r.name is None:
                    unk += 1
                elif r.name == name:
                    correct += 1
                else:
                    wrong += 1
                    print(f"  ✗ {img.name}: 认成 {r.name} (真={name}, score={r.score:.2f})")
    print(f"\n=== 端到端 register→recognize（微调检测 + CLIP 匹配）===")
    print(f"识别正确 {correct}/{total} = {correct/total:.0%}")
    print(f"错认 {wrong}/{total} = {wrong/total:.0%}；unknown {unk}/{total} = {unk/total:.0%}；未检出 {nodet}/{total} = {nodet/total:.0%}")
    print(f"(检测召回 {(total-nodet)}/{total} = {(total-nodet)/total:.0%})")


if __name__ == "__main__":
    main()
