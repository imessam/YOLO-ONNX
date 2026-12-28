# Release Notes / Changes

## Unreleased (`feat/rfdetr-arch-refactor`)

> Refactors `YOLO-ONNX` to match the `RF-DETR-ONNX` architecture, removes committed binary weights, adds full Python/PyTorch parity, and introduces demos, benchmarks, and MkDocs documentation.

### Architecture & Shared Libraries

- **refactor:** reorganize repository into `cpp/`, `python/`, `libs/DetectionData/`, `tools/`, `tests/`, `demos/`, `benchmarks/`, and `docs/` matching `RF-DETR-ONNX`
- **feat:** adopt shared `libs/DetectionData` (`detectiondata::Detection`, `BoundingBox`, `NormalizedBoundingBox`, `Detections`) with optional OpenCV-free `Mask` (`detection_cv.hpp` bridge) across C++ and Python
- **feat:** add unified `cpp/include/logger.hpp` adapter supporting external `imessam/Logger` (`find_package(Logger QUIET)` or `-DFETCH_EXTERNAL_LOGGER=ON`) with automatic thread-safe header-only fallback
- **feat:** add `Provider` enum (`AUTO`, `TensorRT`, `CUDA`, `CPU`) with `providerFromString()` / `providerToString()` and configurable TensorRT FP16 engine caching (`trt_cache_path`) in both C++ and Python
- **feat:** add full Python inference package (`python/modules/{model,onnx_runtime,utils}.py`) and CLI (`python/inference.py`)
- **refactor:** upgrade to C++23 (`cxx_std_23`), restore `cpp/cmake/common.cmake`, introduce `enum class YoloError` and `YoloUtils`, switch `YOLOModel` to `create()` / `std::expected` (zero exceptions, zero mutable out-parameters, zero anonymous namespaces), and bump `DetectionData` and `OnnxRuntime` submodules

### Inference & Model Support

- **feat:** support both standard NMS YOLO heads (`[1, 4+C, N]` and `[1, N, 4+C]`, e.g., YOLOv8 / YOLO11 / YOLO12) and end-to-end NMS-free heads (`[1, N, 6]`, e.g., YOLOv10 / YOLO26) with `YoloOutputFormat::{AUTO, NMS, END2END}`
- **fix:** replace integer truncation before un-letterboxing with float-accurate `scaleBoxFromLetterbox()` / `scale_box_from_letterbox()` and class-aware NMS (`NMS_CLASS_OFFSET = 7680.0`)
- **fix:** share a process-wide `Ort::Env` singleton, add dynamic-batch/dynamic-shape safe GPU warmup, and preserve full IEEE-754 FP16 input/output conversion via `cv::convertFp16`
- **chore:** remove committed binary weights, TensorRT `.engine` files, and static result images; ignore `models/{onnx,torch,trt_engines}/*`, `weights/`, `*.onnx`, `*.pt`, `*.engine`, `*.json`, and `site/`

### Export, Demos & Benchmarks

- **feat:** add fresh Ultralytics ONNX export pipeline (`tools/export_yolo.py`) and FP16 / mixed-precision converter (`tools/export_fp16.py`)
- **feat:** add C++ (`cpp/examples/demo.cpp` / `yolo_demo`) and Python (`python/demo.py`) demos with `demos/run_demo.sh`
- **feat:** add full benchmarking suite (`benchmarks/run_benchmarks.sh`, `benchmarks/generate_report.py`, `python/benchmarks/benchmark.py`, `cpp/benchmarks/benchmark.cpp`) supporting `-d <cpu|gpu|all>`, `-n`, `-c`, `-s`, `-r`, `-o`, `-m`, and `-v`

### Build System, Tests & Docs

- **chore:** modernize C++20 CMake build with `ONNXRUNTIME_POSSIBLE_PATHS` auto-discovery, system `GTest` preference with `FetchContent` fallback, and opt-in `clang-tidy` (`-DENABLE_CLANG_TIDY=OFF`, never runs `--fix`)
- **refactor:** resolve all `clang-tidy` warnings using `private: static constexpr` member constants, `std::span`, `std::array`, and private member helpers (zero warnings with `-DENABLE_CLANG_TIDY=ON`)
- **test:** add C++ GTest suites (`test_utils`, `test_model` covering synthetic FP32/FP16 NMS, END2END, and real `yolo11n.onnx`), Python `pytest python/tests/`, and PyTorch vs. Python ONNX vs. C++ ONNX equivalence suite (`tests/test_equivalence.py`)
- **docs:** add MkDocs Material site (`mkdocs.yml`, `docs/`, `.github/workflows/deploy-docs.yml`), `changes.md`, and updated `README.md` with verified accuracy and CPU benchmark numbers

### Shared Core Migration & CI

- **refactor:** consume standalone `libs/OnnxRuntime`, `libs/DetectionData`, and `libs/Logger` git submodules
- **refactor:** re-export `onnx_runtime_wrapper` and `detection_data` in Python (`python/modules/onnx_runtime.py`, `python/modules/model.py`, `pyproject.toml`)
- **refactor:** adopt `Template_cpp_python` CMake layout with no global `include_directories()`, no global `CMAKE_CXX_STANDARD`, and only `ENABLE_TESTS` as a top-level option (removing `cpp/cmake/common.cmake`)
- **chore:** add root `.clang-tidy` and update `.github/workflows/ci.yml` (`submodules: recursive`, C++ Release build, `ctest`, `clang-tidy --warnings-as-errors='*'`, `pytest`, and `mkdocs build --strict`) plus `.github/workflows/deploy-docs.yml` (`submodules: recursive`)

### Performance & Equivalence Updates

- **perf(cpp):** letterbox in BGR before color conversion and replace the scalar HWC→CHW loop in `YOLOModel::preprocess()` with `cv::dnn::blobFromImage(..., swapRB=true, crop=false, CV_32F)` — reducing C++ GPU median preprocessing on `yolo26n` from `4.67 ms` → `1.69–1.81 ms` (2.6× faster)
- **perf(cpp):** flip `postprocessNms()` loop order for channels-first tensors (`[1, 4+C, N]`) to a contiguous row-major class scan into `thread_local` buffers — reducing C++ GPU median postprocessing from `1.93 ms` → `1.43 ms`
- **fix(cmake):** add `libs/OnnxRuntime/cpp/include/onnx_runtime` to `libs_include_yolo_onnx` in `libs/CMakeLists.txt` so `#include "onnx_runtime.hpp"` resolves without a directory prefix
- **test:** add `-e` / `--end2end` flag to `tests/run_tests.sh` and `--end2end` / `--onnx <path>` auto-detection to `tests/generate_reference.py` so both standard NMS (`[1, 4+C, N]`) and end-to-end NMS-free (`[1, N, 6]`) YOLO exports pass PyTorch vs. Python ONNX vs. C++ ONNX equivalence verification


