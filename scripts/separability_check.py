# scripts/separability_check.py
"""识别可分性验证：对 samples/real/<个体>/ 下图片 register→recognize→测量余弦分布→报告。
用法: python scripts/separability_check.py --samples samples/real --out /tmp/sep.md
需先 bootstrap。把每个子目录当作一只龟，目录名=龟名，内含 3-5 张背甲图。"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from turtle_ai.config import DATA_DIR, DETECT_CONF
from turtle_ai.detector import TurtleDetector
from turtle_ai.embedder import CarapaceEmbedder
from turtle_ai.pool import Pool
from turtle_ai.separability import measure_pairs, separability_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="samples/real")
    ap.add_argument("--db", default=str(DATA_DIR / "sep.sqlite"))
    ap.add_argument("--conf", type=float, default=DETECT_CONF,
                    help=f"检测置信度阈值（默认 {DETECT_CONF}；网络缩略图可降到 0.10-0.15）")
    ap.add_argument("--out", default=None, help="markdown 报告输出路径")
    ap.add_argument("--plot", default=None, help="余弦分布直方图输出路径 (.png)")
    args = ap.parse_args()

    det, emb = TurtleDetector(conf=args.conf), CarapaceEmbedder()
    root = Path(args.samples)
    individuals = sorted(p for p in root.iterdir() if p.is_dir())
    if not individuals:
        print(f"(未在 {root} 找到个体子目录；先跑 scripts/fetch_turtle_images.py)")
        return

    gallery = {}
    if Path(args.db).exists():
        Path(args.db).unlink()
    with Pool(args.db) as pool:
        for d in individuals:
            imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
            vecs = []
            for img in imgs:
                try:
                    ds = det.detect(str(img))
                except Exception as e:
                    print(f"warn: {img} 检测异常({type(e).__name__})，跳过", file=sys.stderr)
                    continue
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
        "> 本报告基于网络抓取图（多为必应缩略图，低分辨率、非俯视），属弱验证；真·俯视背甲实拍后应复测。",
    ]
    md = "\n".join(lines)
    print("\n" + md)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"\n报告已存: {args.out}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(self_s, bins="auto", alpha=0.6,
                label=f"self-pair (mean {s['self_mean']:.3f})", color="#2ca02c")
        if cross_s:
            ax.hist(cross_s, bins="auto", alpha=0.6,
                    label=f"cross-turtle (mean {s['cross_mean']:.3f})", color="#d62728")
        ax.axvline(s["self_mean"], color="#2ca02c", ls="--", lw=1)
        ax.axvline(s["cross_mean"], color="#d62728", ls="--", lw=1)
        ax.set_xlabel("cosine similarity")
        ax.set_ylabel("vector-pair count")
        ax.set_title(f"turtle separability: {s['verdict']} (gap={s['gap']:.3f})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)
        print(f"可分性分布图已存: {args.plot}")


if __name__ == "__main__":
    main()
