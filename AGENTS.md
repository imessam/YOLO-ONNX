# AGENTS.md

## Layout
- `cpp/`: C++20 static library (`yolo_onnx`), examples, benchmark, GTest suite.
- `python/`: Python package (`python/modules/`), CLI (`python/inference.py`), benchmark, pytest suite.
- `libs/DetectionData/`: Shared OpenCV-free detection structs + optional `detection_cv.hpp` bridge.
- `tools/`: `export_yolo.py`, `export_fp16.py`, `download_onnx.sh`.
- `tests/`: End-to-end Ultralytics PyTorch vs Python ONNX vs C++ ONNX equivalence suite.
- `models/`: Gitignored model artifacts (never commit `.onnx`, `.pt`, `.pth`, or `.engine`).

## Common Commands
- Export fresh model: `uv run python tools/export_yolo.py --model yolo11n --output models/onnx --opset 17`
- Full validation: `bash tests/run_tests.sh -d cpu -o <path/to/onnxruntime>`
- Python tests: `uv run pytest python/tests/`
- C++ tests: `ctest --test-dir cpp/build --output-on-failure`
