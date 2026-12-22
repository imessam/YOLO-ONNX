# YOLO-ONNX

High-performance **C++20** and **Python** ONNX Runtime inference library for Ultralytics YOLO models, sharing the same repository architecture, `libs/DetectionData` structures, `OnnxRuntimeSession`, and optional `imessam/Logger` integration as `RF-DETR-ONNX`.

## Features

- **Unified architecture** with `RF-DETR-ONNX` (`cpp/`, `python/`, `libs/DetectionData/`, `tools/`, `tests/`).
- **Standard NMS & End-to-End NMS-free support**:
  - YOLOv8 / YOLO11 / YOLO12 (`[1, 4+C, N]` and `[1, N, 4+C]`) with float-accurate un-letterboxing and class-aware NMS.
  - YOLOv10 / YOLO26 end-to-end NMS-free (`[1, N, 6]`).
- **Hardened `OnnxRuntimeSession`**: shared process-wide `Ort::Env`, `Provider` filtering (`AUTO`, `TensorRT`, `CUDA`, `CPU`), configurable TensorRT FP16 engine cache, dynamic-batch safe warmup, and IEEE-754 FP16 input/output conversion.
- **Zero committed binary weights**: export fresh ONNX models on demand with `tools/export_yolo.py` (Ultralytics).
- **Shared `libs/DetectionData`** with optional OpenCV-free `Mask` support (`detection_cv.hpp` bridge for OpenCV users).
- **Optional `imessam/Logger`**: uses installed or fetched `Logger::logger` with automatic thread-safe header-only fallback.

## Export a Fresh Ultralytics Model

```bash
uv sync --extra export
uv run python tools/export_yolo.py --model yolo11n --output models/onnx --opset 17
```

Convert to pure FP16 or mixed precision:

```bash
uv run python tools/export_fp16.py --model models/onnx/yolo11n.onnx --output models/onnx/yolo11n_fp16.onnx
```

## C++ Build & Usage

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTS=ON -DONNXRUNTIME_ROOT_DIR=/path/to/onnxruntime
cmake --build cpp/build -j$(nproc)
ctest --test-dir cpp/build --output-on-failure
```

```bash
./cpp/build/examples/yolo_image_inference \
  --model models/onnx/yolo11n.onnx \
  --labels assets/coco.names \
  --image assets/drone_street.jpg \
  --device cpu \
  --output output/yolo_out.jpg
```

## Python Usage

```bash
uv sync --extra test
uv run python python/inference.py \
  --model models/onnx/yolo11n.onnx \
  --labels assets/coco.names \
  --image assets/drone_street.jpg \
  --device cpu \
  --output output/yolo_out.jpg
```

## Validation Pipeline

```bash
bash tests/run_tests.sh -d cpu -o /path/to/onnxruntime
```

Runs C++ unit tests (`ctest`), Python unit tests (`pytest python/tests/`), fresh Ultralytics `yolo11n` export (when missing), and PyTorch vs. Python ONNX vs. C++ ONNX equivalence verification.
