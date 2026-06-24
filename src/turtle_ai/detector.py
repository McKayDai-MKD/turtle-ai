# src/turtle_ai/detector.py
"""龟检测器：优先用微调 YOLOv8n（models/turtle_yolov8n.pt），
否则回退零样本 YOLO-World（需 set_classes）。detect() 接口对两者一致。"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .config import DETECTOR_MODEL, DETECTOR_CLASSES, DETECT_CONF


@dataclass
class Detection:
    box: tuple[int, int, int, int]   # x1, y1, x2, y2
    crop: np.ndarray                 # H,W,3 uint8 BGR
    conf: float


def _load_image(image) -> np.ndarray:
    import cv2
    if isinstance(image, (str, Path)):
        return cv2.imread(str(image))
    return image


class TurtleDetector:
    def __init__(self, weights=None, classes=DETECTOR_CLASSES, conf=DETECT_CONF):
        from .config import detector_weights, FINETUNED_WEIGHTS
        if weights is None:
            weights = str(FINETUNED_WEIGHTS) if FINETUNED_WEIGHTS.exists() else detector_weights()
        self.conf = conf
        # 微调权重是普通 YOLOv8（类别已固化）；零样本 world 权重需 set_classes
        if "world" in str(weights).lower():
            from ultralytics import YOLOWorld
            self.model = YOLOWorld(weights)
            self.model.set_classes(list(classes))
            self.backend = "yolo-world"
        else:
            from ultralytics import YOLO
            self.model = YOLO(weights)
            self.backend = "finetuned"

    def detect(self, image) -> list[Detection]:
        img = _load_image(image)
        if img is None:                       # 读不了（损坏/不存在）→ 空结果，不崩
            return []
        results = self.model.predict(image, conf=self.conf, verbose=False)
        if not results:                       # ultralytics 偶尔返回空列表 → 不再 [0] 越界
            return []
        res = results[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = (int(t) for t in b.xyxy[0].tolist())
            conf = float(b.conf[0])
            crop = img[y1:y2, x1:x2]
            out.append(Detection((x1, y1, x2, y2), crop, conf))
        return out
