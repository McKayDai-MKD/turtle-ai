# src/turtle_ai/annotate.py
"""Render boxes/names and discover contact sheets."""
from pathlib import Path
import numpy as np


def _to_ndarray(image):
    if isinstance(image, (str, Path)):
        import cv2
        return cv2.imread(str(image))
    return image


def draw(image, recognitions, out_path=None):
    import cv2
    img = _to_ndarray(image).copy()
    for r in recognitions:
        x1, y1, x2, y2 = r.box
        label = f"{r.name} {r.score:.2f}" if r.name else f"unknown {r.score:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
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
