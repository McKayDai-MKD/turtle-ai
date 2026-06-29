# src/turtle_ai/annotate.py
"""Render boxes/names and discover contact sheets."""
from pathlib import Path
import numpy as np


def _to_ndarray(image):
    if isinstance(image, (str, Path)):
        import cv2
        return cv2.imread(str(image))
    return image


def _zh_font(size):
    """找一个支持中文的字体；没有则 fallback（中文会失败但不崩）。"""
    from PIL import ImageFont
    for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
              "/usr/share/fonts/truetype/arphic/uming.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw(image, recognitions, out_path=None):
    """画框+ID。用 PIL 画以支持中文（cv2.putText 写中文乱码）。
    unknown 用红框，已识别用绿框，便于一眼区分新龟。"""
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    img = _to_ndarray(image).copy()
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    H, W = img.shape[:2]
    font = _zh_font(max(24, int(min(W, H) / 40)))   # 按图大小自适应字号
    for r in recognitions:
        x1, y1, x2, y2 = r.box
        known = r.name is not None
        color = (0, 255, 0) if known else (255, 0, 0)            # 绿=识别 / 红=unknown
        label = f"{r.name} {r.score:.2f}" if known else f"unknown {r.score:.2f}"
        dr.rectangle([x1, y1, x2, y2], outline=color, width=max(3, W // 400))
        # 文字背景条，避免压在龟上看不清
        try:
            tw, th = dr.textbbox((0, 0), label, font=font)[2:]
        except Exception:
            tw, th = font.getsize(label) if hasattr(font, "getsize") else (120, 24)
        ty = max(0, y1 - th - 6)
        dr.rectangle([x1, ty, x1 + tw + 8, ty + th + 4], fill=color)
        dr.text((x1 + 4, ty + 2), label, fill=(0, 0, 0), font=font)
    img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    if out_path is not None:
        cv2.imwrite(str(out_path), img)
    return img


def contact_sheet(images_by_label: dict, out_path, cell=(160, 160), cols=4):
    """images_by_label: {label: [PIL.Image, ...]}. Writes one row per label."""
    from PIL import Image
    rows = []
    for label, imgs in sorted(images_by_label.items(), key=lambda kv: str(kv[0])):
        cells = [im.resize(cell) for im in imgs[:cols]]
        while len(cells) < cols:
            cells.append(Image.new("RGB", cell, (40, 40, 40)))
        row = Image.new("RGB", (cell[0] * cols, cell[1]), (0, 0, 0))
        for i, c in enumerate(cells):
            row.paste(c, (i * cell[0], 0))
        rows.append(row)
    if not rows:
        sheet = Image.new("RGB", (cell[0] * cols, cell[1]), (0, 0, 0))
    else:
        sheet = Image.new("RGB", (cell[0] * cols, cell[1] * len(rows)), (0, 0, 0))
        for i, r in enumerate(rows):
            sheet.paste(r, (0, i * cell[1]))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(out_path))
    return str(out_path)
