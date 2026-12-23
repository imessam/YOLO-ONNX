# Export Tools

## Export a Fresh Ultralytics YOLO Model

`tools/export_yolo.py` downloads weights into a temporary directory, exports ONNX cleanly via Ultralytics, and copies only the resulting `.onnx` file into `models/onnx/` (gitignored).

```bash
uv sync --extra export

# Standard NMS model (e.g. YOLOv8, YOLO11, YOLO12)
uv run python tools/export_yolo.py --model yolo11n --output models/onnx --opset 17

# End-to-end NMS-free model (when supported by the Ultralytics variant)
uv run python tools/export_yolo.py --model yolo10n --output models/onnx --opset 17 --end2end

# Dynamic batch/spatial axes or simplified graph
uv run python tools/export_yolo.py --model yolo11n --imgsz 640 --dynamic --simplify
```

## Convert to FP16 / Mixed Precision

`tools/export_fp16.py` converts an existing FP32 `.onnx` model to pure FP16 or GPU-verified mixed precision using `onnxconverter-common`:

```bash
# Pure FP16 (FP16 inputs/outputs; handled natively by OnnxRuntimeSession)
uv run python tools/export_fp16.py \
  --input models/onnx/yolo11n.onnx \
  --output models/onnx/yolo11n_fp16.onnx \
  --no-keep-io-types

# FP16 compute with FP32 I/O tensors
uv run python tools/export_fp16.py \
  --input models/onnx/yolo11n.onnx \
  --output models/onnx/yolo11n_keep_io_fp16.onnx \
  --keep-io-types

# Auto mixed precision (requires CUDA GPU + .npy sample input)
uv run python tools/export_fp16.py \
  --input models/onnx/yolo11n.onnx \
  --mixed-precision \
  --sample-input sample.npy
```
