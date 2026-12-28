# Python API Reference

Auto-generated API documentation for all Python modules in the `python/modules/` package.

---

## `modules.model`

High-level interface for Ultralytics YOLO ONNX inference (standard NMS and end-to-end NMS-free heads). Returns shared `Detection` objects from ``detection_data`` (in `libs/OnnxRuntime, libs/DetectionData`).

::: modules.model.YOLOModel
    options:
      show_root_heading: true
      members:
        - __init__
        - predict
        - save_detections

---

## `modules.onnx_runtime`

Re-exports the shared `OnnxRuntimeSession` from ``onnx_runtime_wrapper`` (`libs/OnnxRuntime, libs/DetectionData`), supporting `device` (`"gpu"` / `"cpu"`), `provider` (`"auto"` / `"tensorrt"` / `"cuda"` / `"cpu"`), and `trt_cache_path`.

::: onnx_runtime_wrapper.session.OnnxRuntimeSession
    options:
      show_root_heading: true
      members:
        - __init__
        - run
        - get_input_shape
        - get_input_name
        - get_output_names
        - get_active_provider
        - get_inputs

---

## `modules.utils`

::: modules.utils
    options:
      show_root_heading: true
      members:
        - open_image
        - letterbox
        - scale_box_from_letterbox
        - nms_boxes
        - load_class_names
        - class_color
        - draw_detections

---

## Data Structures (`libs/OnnxRuntime, libs/DetectionData`)

### `Detection`

| Field | Type | Description |
|-------|------|-------------|
| `box` | `BoundingBox \| None` | Pixel bounding box (`.x`, `.y`, `.width`, `.height`, `.to_list()`) |
| `normalized_box` | `NormalizedBoundingBox \| None` | Normalized `[0, 1]` bounding box |
| `conf` | `float` | Confidence score in `[0, 1]` |
| `class_id` | `int` | Predicted class index |
| `track_id` | `int` | Optional tracking ID (`-1` when untracked) |
| `is_tracked` | `bool` | Whether the detection is tracked |
| `mask` | `np.ndarray \| None` | Optional binary uint8 segmentation mask `(H, W)` |

### Timings Dictionary

| Key | Description |
|-----|-------------|
| `"preprocess"` | BGR→RGB, letterbox, normalize, tensor layout (ms) |
| `"ort_run"` | ONNX Runtime session execution (ms) |
| `"postprocess"` | Output decoding, float un-letterbox, class-aware NMS (ms) |
| `"total"` | End-to-end wall time including image loading (ms) |

---

## Constants

| Constant | Value | Description |
|----------|-------|-------------|
| `DEFAULT_CONFIDENCE_THRESHOLD` | `0.25` | Default score cutoff |
| `DEFAULT_IOU_THRESHOLD` | `0.45` | Default NMS IoU threshold |
| `DEFAULT_MAX_NUMBER_BOXES` | `300` | Max detections returned |
| `DEFAULT_INPUT_SIZE` | `640` | Fallback input spatial size |
