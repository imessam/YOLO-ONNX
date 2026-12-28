# YOLO-ONNX Benchmark Results

**Generated:** 2026-12-28 19:57:33

## System Information

| Component | Details |
| :--- | :--- |
| **CPU** | AMD Ryzen 5 7600 6-Core Processor |
| **CPU Cores / Threads** | 6 cores / 12 threads |
| **RAM** | 7.3 GB |
| **GPU** | NVIDIA GeForce RTX 4060 (8.0 GB VRAM, driver 621.47) |

---

## Summary

- **Total benchmarks:** 8
- **Python benchmarks:** 4
- **C++ benchmarks:** 4
- **CPU benchmarks:** 4
- **GPU benchmarks:** 4

- **Iterations per benchmark:** 10

## Model: yolo11n

### Images

| Implementation | Device | Preprocess (ms) | ORT Run (ms) | Postprocess (ms) | Total (ms) | FPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Python | CPU | **1.08** | **22.05** | 1.42 | **24.82** | **40.29** 🚀 |
| Python | GPU | 1.15 | 23.33 | 1.44 | 25.19 | 39.69 |
| C++ | CPU | 2.93 | 30.79 | 0.74 | 35.38 | 28.26 |
| C++ | GPU | 1.92 | 27.25 | **0.55** | 29.89 | 33.46 |

---

## Model: yolo26n

### Images

| Implementation | Device | Preprocess (ms) | ORT Run (ms) | Postprocess (ms) | Total (ms) | FPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Python | CPU | 2.08 | 22.34 | 1.71 | 26.90 | 37.18 |
| Python | GPU | **1.22** | 19.81 | 1.61 | 23.38 | 42.77 |
| C++ | CPU | 3.09 | 26.97 | 0.73 | 30.83 | 32.43 |
| C++ | GPU | 1.96 | **8.33** | **0.57** | **10.88** | **91.95** 🚀 |

---

*Note: Best performance values are **highlighted in bold**. For timing metrics (ms), lower is better. For FPS, higher is better.*
