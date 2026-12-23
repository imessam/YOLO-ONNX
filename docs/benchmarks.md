# Benchmarks

The `benchmarks/` directory contains an automated performance measurement suite that evaluates both the Python and C++ implementations across CPU and GPU providers.

---

## How It Works

1. **Exports fresh model (if missing)** — runs `tools/export_yolo.py --model yolo11n` when `models/` contains no `.onnx` files
2. **Builds C++** — compiles `yolo_benchmark` in Release mode
3. **Runs inference** — iterates over all discovered `.onnx` models × selected devices (`cpu`, `gpu`, or `all`) over `benchmarks/assets/images/`
4. **Generates report** — aggregates JSON results into `benchmarks/results/results.md`

---

## Running Benchmarks

```bash
# CPU-only benchmark (5 iterations, no cooldown)
./benchmarks/run_benchmarks.sh -d cpu -n 5 -c 0 -s 0 -o /path/to/onnxruntime

# Full CPU + GPU benchmark with verbose logging
./benchmarks/run_benchmarks.sh -n 10 -v
```

### Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `-n <int>` | `10` | Number of iterations per run |
| `-c <float>` | `2` | Cooldown period in seconds between runs |
| `-s <float>` | `0.1` | Sleep delay between per-image iterations |
| `-d <mode>` | `all` | Devices to benchmark: `cpu`, `gpu`, or `all` |
| `-m <path>` | *(discover all)* | Benchmark a single ONNX model |
| `-r <dir>` | `benchmarks/results` | Custom output directory for JSON and Markdown report |
| `-o <path>` | *(auto)* | ONNX Runtime root directory |
| `-v` | Off | Enable verbose per-iteration output |

---

## Verified CPU Benchmark Results

Measured on **Intel(R) Xeon(R) CPU @ 2.00GHz** (4 cores / 4 threads, 15.6 GB RAM, CPU-only, 5 iterations over 4 images — full report in `benchmarks/results/results.md`):

### Model: `yolo11n` (640×640)

| Implementation | Device | Preprocess (ms) | ORT Run (ms) | Postprocess (ms) | Total (ms) | FPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Python | CPU | **2.02** | **39.58** | 3.06 | **44.27** | **22.59** |
| C++ | CPU | 3.08 | 81.45 | **2.81** | 95.07 | 10.52 |

!!! note
    On this CPU host, Python used the PyPI `onnxruntime-gpu` CPU kernel wheel while C++ linked against ONNX Runtime SDK v1.21.0; ORT kernel latency differs accordingly. GPU numbers (CUDA / TensorRT FP16) are generated automatically when run on an NVIDIA host with `-d gpu` or `-d all`.

---

## Generating a Report Standalone

```bash
python3 benchmarks/generate_report.py \
  --results-dir benchmarks/results \
  --output benchmarks/results/results.md
```

---

## Benchmarking Architecture

```mermaid
flowchart TD
    A[run_benchmarks.sh] --> B{Models found?}
    B -- No --> C[Export yolo11n.onnx via Ultralytics]
    B -- Yes --> D[Build C++ yolo_benchmark]
    C --> D
    D --> E[Run Python benchmarks]
    D --> F[Run C++ benchmarks]
    E --> G[Save JSON results]
    F --> G
    G --> H[generate_report.py]
    H --> I[results/results.md]
```
