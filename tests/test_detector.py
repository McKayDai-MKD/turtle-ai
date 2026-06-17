# tests/test_detector.py
from pathlib import Path
import pytest
from turtle_ai.detector import TurtleDetector, Detection

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.mark.slow
def test_detect_finds_turtle():
    turtle_imgs = sorted((SAMPLES / "dazhuang").glob("*.jpg"))
    if not turtle_imgs:
        pytest.skip("no sample turtle images")
    det = TurtleDetector()
    ds = det.detect(turtle_imgs[0])
    assert len(ds) >= 1
    assert isinstance(ds[0], Detection)
    assert ds[0].crop.ndim == 3
