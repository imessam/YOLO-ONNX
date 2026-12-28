# YOLO-ONNX

High-performance **C++23** and **Python** ONNX Runtime inference library for Ultralytics YOLO models, sharing the same modular repository architecture, [`libs/DetectionData`](https://github.com/imessam/YOLO-ONNX) structures, `OnnxRuntimeSession`, and optional `imessam/Logger` integration as `RF-DETR-ONNX`.

| Original Image | YOLO11n ONNX Output |
| :---: | :---: |
| ![Original](assets/drone_street.jpg) | ![YOLO11n Demo](assets/yolo_demo.jpg) |

## Key Features

- **Unified architecture with `RF-DETR-ONNX`**: clean separation across `cpp/`, `python/`, `libs/DetectionData/`, `tools/`, `tests/`, `demos/`, `benchmarks/`, and `docs/`.
- **Standard NMS & End-to-End NMS-Free outputs (all Ultralytics YOLO models; YOLO11 and YOLO26 tested)**:
  - Standard NMS heads (`[1, 4+C, N]` and `[1, N, 4+C]`, e.g., YOLOv8 / YOLO11 / YOLO12 / YOLO26) with float-accurate un-letterboxing and class-aware NMS.
  - End-to-end NMS-free heads (`[1, N, 6]`, e.g., YOLOv10 / YOLO26).
- **Hardened `OnnxRuntimeSession`**: shared process-wide `Ort::Env`, `Provider` filtering (`AUTO`, `TensorRT`, `CUDA`, `CPU`), configurable TensorRT FP16 engine cache (`trt_cache_path`), dynamic-shape safe warmup, and IEEE-754 FP16 input/output conversion.
- **Zero committed weights**: export fresh ONNX models on demand with `tools/export_yolo.py` (Ultralytics).
- **Shared `libs/DetectionData`**: identical OpenCV-free `Detection` + optional `Mask` structs across C++ (`detection_cv.hpp` bridge) and Python.
- **Optional `imessam/Logger`**: uses installed or fetched `Logger::logger` with automatic thread-safe header-only fallback.

## Quick Navigation

- [Installation](installation.md) — Python (`uv`) and C++20 (`cmake`) setup
- [Quick Start](quickstart.md) — run C++ and Python demos and inference
- [Python API](python_api.md) — auto-generated `YOLOModel`, `OnnxRuntimeSession`, and utility docs
- [C++ API](cpp_api.md) — `yolo::YOLOModel`, `Provider`, `Timings`, and CMake options
- [Export Tools](tools.md) — fresh Ultralytics export and FP16 conversion
- [Benchmarks](benchmarks.md) — automated CPU/GPU benchmarking suite
- [Changelog](changes.md) — release notes and architecture migration history
