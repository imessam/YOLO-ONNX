# YOLO-ONNX Benchmark Results

**Generated:** 2026-12-23 08:34:27

## System Information

| Component | Details |
| :--- | :--- |
| **CPU** | Intel(R) Xeon(R) CPU @ 2.00GHz |
| **CPU Cores / Threads** | 4 cores / 4 threads |
| **RAM** | 15.6 GB |
| **GPU** | Not detected |

---

## Summary

- **Total benchmarks:** 2
- **Python benchmarks:** 1
- **C++ benchmarks:** 1
- **CPU benchmarks:** 2
- **GPU benchmarks:** 0

- **Iterations per benchmark:** 5

## Model: yolo11n

### Images

| Implementation | Device | Preprocess (ms) | ORT Run (ms) | Postprocess (ms) | Total (ms) | FPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Python | CPU | **2.02** | **39.58** | 3.06 | **44.27** | **22.59** 🚀 |
| C++ | CPU | 3.08 | 81.45 | **2.81** | 95.07 | 10.52 |

---

*Note: Best performance values are **highlighted in bold**. For timing metrics (ms), lower is better. For FPS, higher is better.*
