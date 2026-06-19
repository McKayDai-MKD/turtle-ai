# scripts/separability_check.py
"""识别可分性验证：对 samples/real/<个体>/ 下图片 register→recognize→测量余弦分布→报告。
用法: python scripts/separability_check.py --samples samples/real --out /tmp/sep.md
需先 bootstrap。把每个子目录当作一只龟，目录名=龟名，内含 3-5 张背甲图。"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from turtle_ai.config import DATA_DIR
from turtle_ai.detector import TurtleDetector
from turtle_ai.embedder import CarapaceEmbedder
from turtle_ai.pool import Pool
from turtle_ai.separability import measure_pairs, separability_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="samples/real")
    ap.add_argument("--db", default=str(DATA_DIR / "sep.sqlite"))
    ap.add_argument("--out", default=None, help="markdown 报告输出路径")
    args = ap.parse_args()

    det, emb = TurtleDetector(), CarapaceEmbedder()
    root = Path(args.samples)
    individuals = sorted(p for p in root.iterdir() if p.is_dir())
    if not individuals:
        print(f"(未在 {root} 找到个体子目录；先跑 scripts/fetch_baidu_turtles.py)")
        return

    gallery = {}
    if Path(args.db).exists():
        Path(args.db).unlink()
    with Pool(args.db) as pool:
        for d in individuals:
            imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
            vecs = []
            for img in imgs:
                ds = det.detect(str(img))
                if not ds:
                    print(f"warn: {img} 未检测到龟，跳过", file=sys.stderr)
                    continue
                best = max(ds, key=lambda x: x.conf)
                vecs.append(emb.embed(best))
            if vecs:
                gallery[d.name] = np.stack(vecs)
                print(f"{d.name}: {len(vecs)} 向量")

    if len(gallery) < 2:
        print("(至少需 2 只龟才能测可分性)")
        return

    self_s, cross_s = measure_pairs(gallery)
    s = separability_summary(self_s, cross_s)
    lines = [
        "# 乌龟识别可分性报告",
        "",
        f"个体数: {len(gallery)}；自配自对数: {len(self_s)}；跨龟对数: {len(cross_s)}",
        "",
        f"- 自配自余弦均值: {s['self_mean']:.3f}（min {s['self_min']:.3f}）",
        f"- 跨龟余弦均值: {s['cross_mean']:.3f}（max {s['cross_max']:.3f}）",
        f"- 间距 (self−cross): **{s['gap']:.3f}**",
        f"- 判定: **{s['verdict']}**",
        "",
        "## 解读",
        "- `separable`（gap≥0.10）：不同龟易分，管线 OK",
        "- `marginal`（0.05≤gap<0.10）：相似个体勉强可分，v1.1 微调可缓",
        "- `inseparable`（gap<0.05）：相似个体分不开 → 启动 v1.1 度量学习（ArcFace/triplet）",
        "",
        "> 百度图多为非俯视营销图，属弱验证；真·俯视背甲实拍后应复测。",
    ]
    md = "\n".join(lines)
    print("\n" + md)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"\n报告已存: {args.out}")


if __name__ == "__main__":
    main()
