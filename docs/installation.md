# Installation

## Prerequisites

- **Python**: 3.10+ and [`uv`](https://docs.astral.sh/uv/) (recommended)
- **C++20 compiler**: GCC 11+, Clang 14+, or MSVC 2022
- **CMake**: 3.15+
- **OpenCV**: 4.x (`libopencv-dev` on Ubuntu/Debian)
- **ONNX Runtime**: v1.17+ C++ SDK (CPU or GPU/TensorRT build)
- **GoogleTest** *(optional, for `ENABLE_TESTS=ON`)*: system `libgtest-dev` preferred, automatic `FetchContent` fallback

## Clone the Repository

```bash
git clone https://github.com/imessam/YOLO-ONNX.git
cd YOLO-ONNX
```

## Python Setup

```bash
# Core runtime
uv sync

# With Ultralytics ONNX export & FP16 tools
uv sync --extra export

# With tests and documentation tools
uv sync --extra export --extra test --extra docs
```

!!! note
    `pyproject.toml` installs `onnxruntime-gpu` by default for CUDA/TensorRT acceleration. On CPU-only hosts, ONNX Runtime transparently falls back to `CPUExecutionProvider`.

## C++23 Build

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

### Automatic ONNX Runtime Discovery

If `-DONNXRUNTIME_ROOT_DIR` is omitted, CMake searches:

- `/opt/onnxruntime`
- `/usr/local/onnxruntime`
- `cpp/third_party/onnxruntime`
- `third_party/onnxruntime`
- `libs/onnx`
