# YOLO-ONNX

[![C++23](https://img.shields.io/badge/C%2B%2B-23-blue.svg)](https://en.cppreference.com/w/cpp/23)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.17%2B-005CED.svg)](https://onnxruntime.ai/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

High-performance **C++23** and **Python** ONNX Runtime inference library for Ultralytics YOLO models, sharing the same modular architecture, `libs/DetectionData` structures, hardened `OnnxRuntimeSession` (`std::expected<..., YoloError>`), and optional `imessam/Logger` integration as [`RF-DETR-ONNX`](https://github.com/imessam/RF-DETR-ONNX).

| Original Image | YOLO11n ONNX Output |
| :---: | :---: |
| ![Original](assets/drone_street.jpg) | ![YOLO11n Demo](assets/yolo_demo.jpg) |

---

## Quick Start

```bash
# 1. Export a fresh Ultralytics model (no binary weights are committed)
uv sync --extra export
uv run python tools/export_yolo.py --model yolo11n --output models/onnx --opset 17

# 2. Run the combined C++ and Python demo
bash demos/run_demo.sh -d cpu -o /path/to/onnxruntime
```

---

## Features

- **Unified architecture** with `RF-DETR-ONNX` (`cpp/`, `python/`, `libs/DetectionData/`, `tools/`, `tests/`, `demos/`, `benchmarks/`, `docs/`).
- **Standard NMS & End-to-End NMS-free support**:
  - YOLOv8 / YOLO11 / YOLO12 (`[1, 4+C, N]` and `[1, N, 4+C]`) with float-accurate un-letterboxing and class-aware NMS (`NMS_CLASS_OFFSET = 7680.0`).
  - YOLOv10 / YOLO26 end-to-end NMS-free (`[1, N, 6]`).
- **Hardened `OnnxRuntimeSession`**: shared process-wide `Ort::Env`, `Provider` filtering (`AUTO`, `TensorRT`, `CUDA`, `CPU`), configurable TensorRT FP16 engine caching (`trt_cache_path`), dynamic-shape safe warmup, and IEEE-754 FP16 input/output conversion via `cv::convertFp16`.
- **Zero committed binary weights**: fresh ONNX models exported on demand via `tools/export_yolo.py`.
- **Shared `libs/DetectionData`**: identical OpenCV-free `Detection` + optional `Mask` structs across C++ (`detection_cv.hpp` bridge) and Python.
- **Optional `imessam/Logger`**: uses installed or fetched `Logger::logger` (`-DFETCH_EXTERNAL_LOGGER=ON`) with automatic thread-safe header-only fallback.

---

## Project Layout

```text
YOLO-ONNX/
├── assets/                 # Sample image, coco.names, demo output
├── benchmarks/             # run_benchmarks.sh, generate_report.py, assets/, results/
├── cpp/                    # C++23 library, examples (incl. yolo_demo), benchmarks, GTest suite
├── demos/                  # run_demo.sh (runs C++ and Python demos)
├── docs/                   # MkDocs Material documentation source
├── libs/DetectionData/     # Shared OpenCV-free Detection & Mask library (C++ & Python)
├── models/                 # Gitignored runtime models (onnx/, torch/, trt_engines/)
├── python/                 # Python package, inference.py, demo.py, benchmarks, pytest suite
├── tests/                  # PyTorch vs Python ONNX vs C++ ONNX equivalence suite
├── tools/                  # export_yolo.py (Ultralytics), export_fp16.py
├── changes.md              # Release notes / changelog
└── mkdocs.yml              # MkDocs Material configuration
```

---

## Installation

### Python (`uv`)

```bash
uv sync --extra export --extra test --extra docs
```

### C++23 (`cmake`)

```bash
cmake -S cpp -B cpp/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_TESTS=ON \
  -DENABLE_EXAMPLES=ON \
  -DENABLE_BENCHMARKS=ON \
  -DONNXRUNTIME_ROOT_DIR=/path/to/onnxruntime

cmake --build cpp/build -j$(nproc)
ctest --test-dir cpp/build --output-on-failure
```

---

## Inference & Demos

### Combined Demo

```bash
bash demos/run_demo.sh -d cpu -o /path/to/onnxruntime
```

### C++ Inference

```bash
./cpp/build/examples/yolo_image_inference \
  --model models/onnx/yolo11n.onnx \
  --labels assets/coco.names \
  --image assets/drone_street.jpg \
  --device cpu \
  --output output/yolo_cpp.jpg
```

### Python Inference

```bash
uv run python python/inference.py \
  --model models/onnx/yolo11n.onnx \
  --labels assets/coco.names \
  --image assets/drone_street.jpg \
  --device cpu \
  --output output/yolo_py.jpg
```

---

## Fresh Ultralytics & FP16 Export

```bash
# Export FP32 ONNX from Ultralytics
uv run python tools/export_yolo.py --model yolo11n --output models/onnx --opset 17

# Convert to pure FP16
uv run python tools/export_fp16.py \
  --input models/onnx/yolo11n.onnx \
  --output models/onnx/yolo11n_fp16.onnx \
  --no-keep-io-types
```

---

## Benchmarks

Run the automated Python + C++ benchmark suite:

```bash
bash benchmarks/run_benchmarks.sh -d cpu -n 5 -c 0 -s 0 -o /path/to/onnxruntime
```

### Verified CPU Results (`yolo11n`, 640×640)

Measured on **Intel(R) Xeon(R) CPU @ 2.00GHz** (4 cores / 4 threads, 15.6 GB RAM, 5 iterations over 4 images; see [`benchmarks/results/results.md`](benchmarks/results/results.md)):

| Implementation | Device | Preprocess (ms) | ORT Run (ms) | Postprocess (ms) | Total (ms) | FPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Python | CPU | **2.02** | **39.58** | 3.06 | **44.27** | **22.59** |
| C++ | CPU | 3.08 | 81.45 | **2.81** | 95.07 | 10.52 |

*(Python uses the PyPI `onnxruntime-gpu` CPU wheel while C++ links ONNX Runtime SDK v1.21.0.)*

---

## Validation Accuracy

Verified by `tests/test_equivalence.py` comparing PyTorch Ultralytics, Python ONNX, and C++ ONNX on `assets/drone_street.jpg` (see [`tests/results/accuracy_report.md`](tests/results/accuracy_report.md)):

| Asset | Implementation | Torch (ms) | ONNX (ms) | Speedup | Avg IoU | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `drone_street` | Python ONNX | 8433.16 | 70.73 | 119.2× | **0.9679** | PASS |
| `drone_street` | C++ ONNX | 8433.16 | 90.97 | 92.7× | **0.9679** | PASS |

---

## Documentation

Build the MkDocs Material site locally:

```bash
uv sync --extra docs
uv run mkdocs serve        # live preview
uv run mkdocs build --strict
```

See [`changes.md`](changes.md) for detailed release notes.

---

## License

Licensed under the [Apache License 2.0](LICENSE).
