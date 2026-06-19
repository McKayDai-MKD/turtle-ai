# src/turtle_ai/detector.py
"""YOLO-World zero-shot turtle detector."""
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
        from ultralytics import YOLOWorld
        from .config import detector_weights
        if weights is None:
            weights = detector_weights()
        self.model = YOLOWorld(weights)
        self.model.set_classes(list(classes))
        self.conf = conf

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
