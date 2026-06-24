# scripts/det_train.py
"""v1.1 检测微调 POC：用主理人实拍(docs/photos 4 龟)自标中心框训 YOLOv8n，
测 held-out 召回(零样本 0% → 微调后?)。证 fine-tune 能修检测。

自标说明：照片为俯视背甲、龟占满画面，故标签取中心 0.85 框(class 0=turtle)。
局限：仅 4 只龟、全正样本(无负例)→ 学会检测"这几只龟"的新照片，不保证新物种泛化。
用法: python scripts/det_train.py [--epochs 60]
"""
import argparse
import os
import random
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

PHOTOS = Path("/home/mckay/turtle-service/docs/photos")
DET = Path("data/det")
WT = "models/yolov8n.pt"
WT_URL = "https://hf-mirror.com/Ultralytics/YOLOv8/resolve/main/yolov8n.pt"
BOX = "0 0.5 0.5 0.85 0.85"   # class0 turtle, center 85% box


def build_dataset(seed=0):
    random.seed(seed)
    for split in ("train", "val"):
        (DET / "images" / split).mkdir(parents=True, exist_ok=True)
        (DET / "labels" / split).mkdir(parents=True, exist_ok=True)
    n = {"train": 0, "val": 0}
    for d in sorted(p for p in PHOTOS.iterdir() if p.is_dir()):
        imgs = sorted(d.glob("*.jpg")) + sorted(d.glob("*.JPG"))
        random.shuffle(imgs)
        k = max(1, int(round(len(imgs) * 0.75)))
        for i, img in enumerate(imgs):
            split = "train" if i < k else "val"
            name = f"{d.name}_{i}"
            dst = DET / "images" / split / f"{name}.jpg"
            if not dst.exists():
                dst.symlink_to(img.resolve())
            lbf = DET / "labels" / split / f"{name}.txt"
            if not lbf.exists():
                lbf.write_text(BOX + "\n")
            n[split] += 1
    (DET / "data.yaml").write_text(
        f"path: {DET.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: turtle\n")
    print(f"数据集自标完成: train {n['train']} / val {n['val']}（中心 0.85 框）")


def ensure_weights():
    if Path(WT).exists() and Path(WT).stat().st_size > 5_000_000:
        return
    import httpx
    Path(WT).unlink(missing_ok=True)
    print(f"下载 {WT} …")
    r = httpx.get(WT_URL, timeout=120, follow_redirects=True)
    Path(WT).write_bytes(r.content)
    mb = Path(WT).stat().st_size / 1024 / 1024
    if mb < 5:
        raise RuntimeError(f"yolov8n.pt 下载不完整({mb:.1f}MB)，应是 ~6MB")
    print(f"  done ({mb:.1f}MB)")


def train(epochs, imgsz=384, freeze=10):
    from ultralytics import YOLO
    # freeze=10 冻结骨干(0-9层)只训检测头——本机无 AVX2/NNPACK，全量训练不可行
    YOLO(WT).train(data=str(DET / "data.yaml"), epochs=epochs, imgsz=imgsz, device="cpu",
                   freeze=freeze, batch=8, project=str(DET), name="run", exist_ok=True,
                   verbose=False, workers=0)


def eval_recall(conf=0.3):
    import glob
    from ultralytics import YOLO
    cands = glob.glob("runs/**/best.pt", recursive=True) + glob.glob("data/det/**/best.pt", recursive=True)
    if not cands:
        print("找不到 best.pt（训练没成功？）")
        return
    best = max(cands, key=os.path.getmtime)
    val_imgs = sorted((DET / "images" / "val").glob("*.jpg"))
    model = YOLO(best)
    print(f"权重: {best}")
    for c in (0.5, conf, 0.15):
        res = model.predict([str(p) for p in val_imgs], conf=c, verbose=False, device="cpu")
        det = sum(1 for r in res if len(r.boxes) > 0)
        print(f"微调后 val 召回(conf>{c}): {det}/{len(val_imgs)} = {det/len(val_imgs):.0%}")
    full = model.predict([str(p) for p in val_imgs], conf=0.0, verbose=False, device="cpu")
    confs = sorted(float(r.boxes.conf.max()) for r in full if len(r.boxes))
    if confs:
        print(f"  检出置信度: min {confs[0]:.2f} med {confs[len(confs)//2]:.2f} max {confs[-1]:.2f}")
    # 零样本基线（YOLO-World, conf 0.30）
    try:
        from turtle_ai.detector import TurtleDetector
        zs = TurtleDetector()
        dz = sum(1 for p in val_imgs if zs.detect(str(p)))
        print(f"零样本基线 val(conf>0.30): {dz}/{len(val_imgs)} = {dz/len(val_imgs):.0%}")
    except Exception as e:
        print(f"(零样本基线跳过: {e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--skip-train", action="store_true")
    a = ap.parse_args()
    build_dataset()
    ensure_weights()
    if not a.skip_train:
        print(f"训练 YOLOv8n（{a.epochs} epoch, imgsz 512, CPU）…")
        train(a.epochs)
    eval_recall()


if __name__ == "__main__":
    main()
