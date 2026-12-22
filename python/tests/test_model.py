import os
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from PIL import Image
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
PYTHON_DIR = os.path.join(REPO_ROOT, "python")
for p in (REPO_ROOT, PYTHON_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from modules.model import YOLOModel


def _build_synthetic_yolo_onnx(
    out_path: Path,
    out_array: np.ndarray,
    img_size: int = 640,
    fp16: bool = False,
    dynamic_batch: bool = False,
) -> Path:
    elem_type = TensorProto.FLOAT16 if fp16 else TensorProto.FLOAT
    np_dtype = np.float16 if fp16 else np.float32
    arr = out_array.astype(np_dtype)

    init = numpy_helper.from_array(arr, name="out_init")
    node = helper.make_node("Identity", inputs=["out_init"], outputs=["output0"])
    batch_dim = "batch_size" if dynamic_batch else 1
    in_vi = helper.make_tensor_value_info("images", elem_type, [batch_dim, 3, img_size, img_size])
    out_vi = helper.make_tensor_value_info("output0", elem_type, list(arr.shape))

    graph = helper.make_graph([node], "synthetic_yolo", [in_vi], [out_vi], [init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    return out_path


def _nms_output_array() -> np.ndarray:
    arr = np.zeros((1, 9, 10), dtype=np.float32)
    # Class 2 + overlapping duplicate
    arr[0, :4, 0] = [320, 320, 120, 80]
    arr[0, 4 + 2, 0] = 0.92
    arr[0, :4, 1] = [324, 322, 120, 80]
    arr[0, 4 + 2, 1] = 0.70
    # Distinct class 4 at same box
    arr[0, :4, 2] = [320, 320, 120, 80]
    arr[0, 4 + 4, 2] = 0.85
    return arr


@pytest.mark.parametrize("fp16", [False, True])
def test_standard_nms_fp32_and_fp16(tmp_path, fp16):
    model_path = _build_synthetic_yolo_onnx(
        tmp_path / f"yolo_nms_{'fp16' if fp16 else 'fp32'}.onnx",
        _nms_output_array(),
        fp16=fp16,
        dynamic_batch=not fp16,
    )
    model = YOLOModel(str(model_path), device="cpu")
    img = np.full((640, 640, 3), 120, dtype=np.uint8)

    dets, _ = model.predict(img, confidence_threshold=0.25, iou_threshold=0.45)
    assert len(dets) == 2
    assert dets[0].class_id == 2
    assert np.isclose(dets[0].conf, 0.92, atol=5e-3)
    assert dets[0].box.to_list() == [260, 280, 120, 80]
    assert dets[1].class_id == 4


def test_end2end_nms_free_output(tmp_path):
    arr = np.zeros((1, 10, 6), dtype=np.float32)
    arr[0, 0] = [100, 200, 300, 400, 0.88, 1]
    arr[0, 1] = [10, 20, 110, 120, 0.95, 3]
    model_path = _build_synthetic_yolo_onnx(tmp_path / "yolo_e2e.onnx", arr)
    model = YOLOModel(str(model_path), device="cpu")
    img = np.zeros((640, 640, 3), dtype=np.uint8)

    dets, _ = model.predict(img)
    assert len(dets) == 2
    assert dets[0].class_id == 3
    assert np.isclose(dets[0].conf, 0.95, atol=1e-4)
    assert dets[0].box.to_list() == [10, 20, 100, 100]
    assert dets[1].class_id == 1


def test_path_pil_provider_and_save(tmp_path):
    model_path = _build_synthetic_yolo_onnx(tmp_path / "yolo.onnx", _nms_output_array())
    with pytest.raises(ValueError, match="Unsupported provider"):
        YOLOModel(str(model_path), device="gpu", provider="rocm")

    model = YOLOModel(str(model_path), device="gpu", provider="cpu")
    assert model.ort_session_.get_active_provider() == "CPUExecutionProvider"

    img_path = tmp_path / "input.png"
    pil_rgba = Image.new("RGBA", (640, 640), color=(20, 40, 60, 255))
    pil_rgba.save(img_path)

    dets, _ = model.predict(str(img_path))
    assert len(dets) == 2
    dets_gray, _ = model.predict(pil_rgba.convert("L"))
    assert len(dets_gray) == 2

    out_path = tmp_path / "nested" / "annotated.jpg"
    model.save_detections(str(img_path), dets, str(out_path))
    assert out_path.is_file()
