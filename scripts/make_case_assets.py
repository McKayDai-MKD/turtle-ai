# scripts/make_case_assets.py
"""生成 turtle-ai 案例素材（放官网用）到 docs/case-study/turtle-ai/。
- hero 识别图：复用 sift_demo.sqlite gallery，真管线认龟，PIL+wqy 中文标注
- 精度柱状图 / 管线架构图：matplotlib（wqy 中文字体）
- 龟C↔龟D 难例对比图 / demo GIF：PIL
用法: python scripts/make_case_assets.py
"""
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(os.environ.get("TURTLE_ROOT", Path(__file__).resolve().parent.parent))
PHOTOS = ROOT / "docs/photos"
DEMO_DB = ROOT / "codes/turtle-ai/data/reid/sift_demo.sqlite"
OUT = ROOT / "docs/case-study/turtle-ai"
FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
WEB_W = 1280          # 输出图宽


def font(size):
    return ImageFont.truetype(FONT, size)


def split_val(frac=0.75, seed=0):
    random.seed(seed)
    te = {}
    for d in sorted(p for p in PHOTOS.iterdir() if p.is_dir()):
        imgs = sorted(d.glob("*.jpg")) + sorted(d.glob("*.JPG"))
        random.shuffle(imgs)
        k = max(1, int(round(len(imgs) * frac)))
        te[d.name] = imgs[k:]
    return te


# ---------- 1. hero 识别图 ----------
def make_heroes():
    from turtle_ai.detector import TurtleDetector
    from turtle_ai.embedder import CarapaceEmbedder
    from turtle_ai.sift import SIFTExtractor
    from turtle_ai.cascade import cascade_recognize
    from turtle_ai.config import SIFT_MIN_INLIERS
    from turtle_ai.pool import Pool

    det, emb, sift = TurtleDetector(), CarapaceEmbedder(), SIFTExtractor()
    val = split_val()
    with Pool(DEMO_DB) as pool:
        named = pool.named_vectors()
        named_sift = pool.named_sift()
    results = {}
    for name, imgs in val.items():
        for img in imgs[:1]:
            ds = det.detect(str(img))
            if not ds:
                continue
            d = max(ds, key=lambda x: x.conf)
            res = cascade_recognize(d, emb, sift, named, named_sift, head=None)
            results[name] = (img, d.box, res)
            break

    for name, (img, box, res) in results.items():
        ok = res.name == name
        bgr = cv2.imread(str(img))
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil, "RGBA")
        x1, y1, x2, y2 = box
        sc = pil.height / 1000.0
        thick = max(5, int(8 * sc))
        color = (0, 200, 80) if ok else (230, 60, 60)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=thick)
        # 标签条
        f = font(max(26, int(40 * sc)))
        tag = "✓ 识别为 " if ok else "?  "
        tag += f"{res.name}    纹理内点: {int(res.score)}"
        tw, th = draw.textbbox((0, 0), tag, font=f)[2:]
        by = max(0, y1 - th - int(16 * sc))
        draw.rectangle([x1, by, x1 + tw + int(24 * sc), by + th + int(16 * sc)],
                       fill=(10, 20, 16, 210))
        draw.text((x1 + int(12 * sc), by + int(8 * sc)), tag, font=f, fill=color)
        # 右下水印
        wf = font(max(18, int(26 * sc)))
        wm = "turtle-ai · 全分辨率 SIFT 个体识别"
        draw.rectangle([pil.width - int(560 * sc), pil.height - int(44 * sc),
                        pil.width, pil.height], fill=(10, 20, 16, 180))
        draw.text((pil.width - int(548 * sc), pil.height - int(38 * sc)), wm, font=wf, fill=(220, 220, 220))
        pil.thumbnail((WEB_W, WEB_W))
        pil.save(OUT / f"hero_{name}.jpg", quality=88)
        print(f"  hero_{name}.jpg: {tag} ({'OK' if ok else 'WRONG'})")
    return results


# ---------- 2. 精度柱状图 ----------
def make_accuracy_chart():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager as fm
    import matplotlib.pyplot as plt
    fp = fm.FontProperties(fname=FONT)
    fm.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = fp.get_name()
    plt.rcParams["axes.unicode_minus"] = False

    labels = ["raw CLIP", "+ ArcFace", "+ 全分辨率 SIFT\n(单独)", "wired\n(SIFT+回退)"]
    vals = [73.7, 84.2, 89.5, 94.7]
    colors = ["#9aa7b5", "#6f9fcb", "#3f7dab", "#1f9d55"]
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    bars = ax.bar(labels, vals, color=colors, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center",
                va="bottom", fontsize=13, fontweight="bold",
                color="#1f9d55" if v == max(vals) else "#333")
    ax.set_ylim(0, 100)
    ax.set_ylabel("识别准确率（4 龄 / 77 张实拍）", fontsize=11)
    ax.set_title("识别准确率：74% → 94.7%", fontsize=14, fontweight="bold", pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "chart_accuracy.png")
    plt.close(fig)
    print("  chart_accuracy.png")


# ---------- 3. 管线架构图 ----------
def make_pipeline_diagram():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager as fm
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrow
    fp = fm.FontProperties(fname=FONT)
    fm.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = fp.get_name()

    steps = ["俯视龟照", "目标检测\n(YOLOv8n)", "全局嵌入\n(CLIP+ArcFace)",
             "纹理匹配\n(全分辨率 SIFT)", "个体 ID"]
    sub = ["input", "detect", "embed", "match", "output"]
    colors = ["#eef2f6", "#dbe7f3", "#c9ddf0", "#a9d2c2", "#d6efdc"]
    n = len(steps)
    fig, ax = plt.subplots(figsize=(11, 2.5), dpi=150)
    ax.set_xlim(0, n); ax.set_ylim(0, 1); ax.axis("off")
    w = 0.84
    for i, (s, c) in enumerate(zip(steps, colors)):
        x = i + (1 - w) / 2
        ax.add_patch(FancyBboxPatch((x, 0.22), w, 0.56, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=c, ec="#7f8c97", lw=1.2))
        ax.text(i + 0.5, 0.5, s, ha="center", va="center", fontsize=11.5, color="#22323a")
        if i < n - 1:
            ax.add_patch(FancyArrow(i + 0.5 + w / 2 + 0.02, 0.5, 0.16 - 0.04, 0,
                                    width=0.02, head_width=0.10, head_length=0.05,
                                    length_includes_head=True, color="#7f8c97"))
    ax.text(2.5, 0.06, "→ 产品化为多租户 B2B API（FastAPI）：/v1/recognize",
            ha="center", fontsize=10.5, color="#1f9d55", style="italic")
    fig.tight_layout()
    fig.savefig(OUT / "diagram_pipeline.png", bbox_inches="tight")
    plt.close(fig)
    print("  diagram_pipeline.png")


# ---------- 4. 龟C↔龟D 难例对比 ----------
def make_compare(results):
    """results: {name:(img,box,res)}；用 C/D 两张并排 + CLIP混淆→SIFT分开 的叙事。"""
    def crop_card(name):
        img, box, res = results[name]
        bgr = cv2.imread(str(img))
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        pil.thumbnail((620, 620))
        return pil
    c = crop_card("龟C"); d = crop_card("龟D")
    W = c.width + d.width + 60
    H = max(c.height, d.height) + 230
    canvas = Image.new("RGB", (W, H), (252, 253, 250))
    dr = ImageDraw.Draw(canvas, "RGBA")
    canvas.paste(c, (20, 110)); canvas.paste(d, (40 + c.width, 110))
    for label, xoff, cardw in [("龟 C", 20, c.width), ("龟 D", 40 + c.width, d.width)]:
        f = font(40)
        tw = dr.textbbox((0, 0), label, font=f)[2:]
        dr.rectangle([xoff, 40, xoff + tw[0] + 30, 100], fill=(10, 20, 16, 230))
        dr.text((xoff + 15, 48), label, font=f, fill=(0, 200, 80))
    top = font(30); dr.text((20, 20), "同种龟，长相高度相似 —— 谁能分开？", font=top, fill=(60, 60, 60))
    bot = font(26)
    line1 = "全局 CLIP：互相混淆（自信地认错）"
    line2 = "全分辨率 SIFT：龟背纹理=指纹，内点 17 vs 7，准确区分"
    dr.text((20, H - 150), line1, font=bot, fill=(200, 70, 70))
    dr.text((20, H - 105), "→ " + line2, font=bot, fill=(0, 150, 60))
    canvas.save(OUT / "compare_CD.jpg", quality=90)
    print("  compare_CD.jpg")


# ---------- 5. demo GIF（龟照→框→标签 渐显）----------
def make_gif(results):
    name = "龟C"
    img, box, res = results[name]
    bgr = cv2.imread(str(img))
    base = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    base.thumbnail((WEB_W, WEB_W))
    sc = base.height / 1000.0
    x1, y1, x2, y2 = [int(v * (base.width / bgr.shape[1] if i % 2 == 0 else base.height / bgr.shape[0]))
                      for i, v in enumerate(box)]
    thick = max(5, int(8 * sc))
    color = (0, 200, 80)

    def frame(show_box, show_label):
        f = base.copy(); d = ImageDraw.Draw(f, "RGBA")
        if show_box:
            d.rectangle([x1, y1, x2, y2], outline=color, width=thick)
        if show_label:
            ft = font(max(26, int(40 * sc)))
            tag = f"✓ {res.name}    纹理内点: {int(res.score)}"
            tw = d.textbbox((0, 0), tag, font=ft)[2:]
            by = max(0, y1 - tw[1] - int(16 * sc))
            d.rectangle([x1, by, x1 + tw[0] + int(24 * sc), by + tw[1] + int(16 * sc)], fill=(10, 20, 16, 210))
            d.text((x1 + int(12 * sc), by + int(8 * sc)), tag, font=ft, fill=color)
        return f

    frames = [frame(False, False), frame(True, False), frame(True, True), frame(True, True)]
    frames[0].save(OUT / "demo.gif", save_all=True, append_images=frames[1:],
                   duration=900, loop=0, optimize=True)
    print("  demo.gif")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== 1. hero 识别图（真管线）===")
    results = make_heroes()
    print("=== 2. 精度柱状图 ===")
    make_accuracy_chart()
    print("=== 3. 管线架构图 ===")
    make_pipeline_diagram()
    print("=== 4. 龟C↔龟D 难例对比 ===")
    if "龟C" in results and "龟D" in results:
        make_compare(results)
    print("=== 5. demo GIF ===")
    if "龟C" in results:
        make_gif(results)
    print(f"\n全部产出: {OUT}/")
    for f in sorted(OUT.glob("*")):
        print(f"  {f.name}  ({f.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
