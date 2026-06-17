# tests/test_annotate.py
import numpy as np
from turtle_ai.annotate import draw
from turtle_ai.pipeline import Recognition


def test_draw_writes_annotated_image(tmp_path):
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    recs = [Recognition(name="大壮", score=0.91, box=(10, 10, 50, 50), conf=0.9)]
    out = tmp_path / "out.jpg"
    draw(img, recs, out_path=out)
    assert out.exists()
    drawn = __import__("cv2").imread(str(out))
    assert drawn.shape == img.shape      # same dimensions preserved
