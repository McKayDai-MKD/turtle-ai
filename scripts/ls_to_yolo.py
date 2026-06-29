#!/usr/bin/env python3
"""把 Label Studio 导出的 JSON 标注转成 YOLO 训练格式。

用法:
  1. 在 Label Studio 里标完图，点 Export → Export JSON (含图片)
  2. python scripts/ls_to_yolo.py <label-studio-export.json> <输出目录>
  3. 输出目录结构 (YOLO 格式):
       out/images/train/*.jpg   out/images/val/*.jpg
       out/labels/train/*.txt   out/labels/val/*.txt
       out/data.yaml

标注框格式 (每行): <class_id> <x_center> <y_center> <w> <h>  (全归一化 0-1)
单类 turtle: class_id=0
"""
import json
import random
import shutil
import sys
from pathlib import Path


def to_yolo(task, images_dir, labels_dir, frames_dir):
    """单 task → 写一张图 + 一个 label txt 到指定 split 目录。返回标注框数(0=跳过)。"""
    # 从 task data 拿图片引用
    data = task.get("data", {})
    ref = None
    for k in ("image", "img"):
        if k in data and isinstance(data[k], str) and not data[k].startswith("data:"):
            ref = data[k]
            break
    if ref is None and "image" in task and isinstance(task["image"], str) and not task["image"].startswith("data:"):
        ref = task["image"]
    if ref is None:
        print(f"  warn: task {task.get('id','?')} 找不到图片引用，跳过")
        return 0

    name = ref.split("/")[-1]
    src = frames_dir / name
    if not src.exists():
        src = Path(ref)
    if not src.exists():
        print(f"  warn: 找不到原图 {name}，跳过")
        return 0

    ann = task.get("annotations", [])
    if not ann or not ann[0].get("result"):
        print(f"  warn: {name} 无标注框，跳过")
        return 0

    from PIL import Image
    with Image.open(src) as im:
        W, H = im.size

    lines = []
    for r in ann[0]["result"]:
        if r.get("type") != "rectanglelabels":
            continue
        v = r["value"]
        # Label Studio: x/y/w/h 是相对 0-100 的百分比
        x = v["x"] / 100 * W
        y = v["y"] / 100 * H
        w = v["width"] / 100 * W
        h = v["height"] / 100 * H
        xc, yc = x + w / 2, y + h / 2
        lines.append(f"0 {xc/W:.6f} {yc/H:.6f} {w/W:.6f} {h/H:.6f}")

    if not lines:
        return 0

    # 复制图 + 写 txt
    dst_img = images_dir / src.name
    dst_txt = labels_dir / (src.stem + ".txt")
    shutil.copy(src, dst_img)
    dst_txt.write_text("\n".join(lines) + "\n")
    return len(lines)


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    export_json = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    data = json.loads(export_json.read_text())
    tasks = data if isinstance(data, list) else data.get("tasks", [data])

    train_img = out_dir / "images/train"; train_img.mkdir(parents=True, exist_ok=True)
    val_img = out_dir / "images/val"; val_img.mkdir(parents=True, exist_ok=True)
    train_lbl = out_dir / "labels/train"; train_lbl.mkdir(parents=True, exist_ok=True)
    val_lbl = out_dir / "labels/val"; val_lbl.mkdir(parents=True, exist_ok=True)

    frames_dir = Path("/home/mckay/turtle-service/docs/photos/labels/frames")
    random.seed(0)
    total_boxes = 0
    n_train = n_val = 0
    for t in tasks:
        n = to_yolo(t, train_img, train_lbl, frames_dir)  # 先全放 train
        if n == 0:
            continue
        total_boxes += n
        n_train += 1
        # 20% 移到 val
        if random.random() < 0.2:
            name = t["data"].get("image", "x").split("/")[-1]
            stem = Path(name).stem
            shutil.move(str(train_img / name), str(val_img / name))
            shutil.move(str(train_lbl / f"{stem}.txt"), str(val_lbl / f"{stem}.txt"))
            n_train -= 1; n_val += 1

    print(f"\n转换完成: {len(tasks)} 个 task, {total_boxes} 个框 → train {n_train} / val {n_val}")
    print(f"输出: {out_dir}")
    # 写 data.yaml
    yaml = out_dir / "data.yaml"
    yaml.write_text(
        f"path: {out_dir.resolve()}\n"
        "train: images/train\nval: images/val\n\n"
        "names:\n  0: turtle\n"
    )
    print(f"data.yaml → {yaml}")
    print("\n下一步训练: python scripts/det_train.py  # (改成读这个 data.yaml)")


if __name__ == "__main__":
    main()
