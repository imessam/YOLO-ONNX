import os
import sys

import numpy as np

PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

from modules.utils import LetterboxInfo, letterbox, nms_boxes, scale_box_from_letterbox


def test_letterbox_preserves_aspect_ratio():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    img[:, :] = (255, 0, 0)
    out, info = letterbox(img, (640, 640))
    assert out.shape == (640, 640, 3)
    assert np.isclose(info.ratio, 3.2, atol=1e-4)
    assert np.isclose(info.pad_x, 0.0, atol=1e-3)
    assert np.isclose(info.pad_y, 160.0, atol=1e-3)
    assert tuple(out[0, 100]) == (114, 114, 114)
    assert tuple(out[320, 320]) == (255, 0, 0)


def test_scale_box_from_letterbox_float_and_clamp():
    info = LetterboxInfo(ratio=2.0, pad_x=0.0, pad_y=120.0, input_width=640, input_height=640)
    bx, by, bw, bh = scale_box_from_letterbox(10.5, 140.5, 50.5, 200.5, info, 320, 200)
    assert np.isclose(bx, 5.25, atol=1e-3)
    assert np.isclose(by, 10.25, atol=1e-3)
    assert np.isclose(bw, 20.0, atol=1e-3)
    assert np.isclose(bh, 30.0, atol=1e-3)

    cx, cy, cw, ch = scale_box_from_letterbox(-50.0, -10.0, 900.0, 900.0, info, 320, 200)
    assert (cx, cy, cw, ch) == (0.0, 0.0, 320.0, 200.0)


def test_nms_boxes_suppresses_duplicates():
    boxes = np.array(
        [
            [10.0, 10.0, 50.0, 50.0],
            [12.0, 12.0, 50.0, 50.0],
            [200.0, 200.0, 40.0, 40.0],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.7, 0.8], dtype=np.float32)
    kept = nms_boxes(boxes, scores, 0.25, 0.45)
    assert kept == [0, 2]
