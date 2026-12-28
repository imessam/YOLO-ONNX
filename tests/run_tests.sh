#!/bin/bash
set -e

VERBOSE=0
DEVICE="gpu"
MODEL_NAME="yolo11n"
CONF="0.25"
IOU="0.45"
END2END=0

usage() {
    echo "Usage: ./run_tests.sh [OPTIONS]"
    echo "  -d <string> Device to use (gpu/cpu, default: gpu)"
    echo "  -m <name>   Ultralytics model name (default: yolo11n)"
    echo "  -o <path>   ONNX Runtime root directory (optional)"
    echo "  -e          Export/test end-to-end (NMS-free) mode"
    echo "  -v          Enable verbose logging"
    echo "  -h          Show this help message"
    exit 0
}

while getopts "d:m:o:evh" opt; do
    case "$opt" in
        d) DEVICE=$OPTARG ;;
        m) MODEL_NAME=$OPTARG ;;
        o) ONNX_ROOT=$OPTARG ;;
        e) END2END=1 ;;
        v) VERBOSE=1 ;;
        h) usage ;;
        *) usage ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DIR="$REPO_ROOT/tests"
RESULTS_DIR="$TEST_DIR/results"
ASSETS_DIR="$TEST_DIR/assets/images"

VERBOSE_PY_ARG=""
if [ "$VERBOSE" -eq 1 ]; then
    VERBOSE_PY_ARG="--verbose"
fi

CMAKE_ONNX_ARG=""
if [ -n "$ONNX_ROOT" ]; then
    if [[ ! "$ONNX_ROOT" = /* ]]; then
        ONNX_ROOT="$REPO_ROOT/$ONNX_ROOT"
    fi
    CMAKE_ONNX_ARG="-DONNXRUNTIME_ROOT_DIR=$ONNX_ROOT"
fi

echo ">>> Cleaning old results..."
rm -rf "$RESULTS_DIR/python_onnx" "$RESULTS_DIR/cpp_onnx" "$RESULTS_DIR/reference"
mkdir -p "$RESULTS_DIR/python_onnx" "$RESULTS_DIR/cpp_onnx" "$RESULTS_DIR/reference"

echo ">>> Syncing Python environment..."
cd "$REPO_ROOT"
uv sync --extra export --extra test

echo ">>> Ensuring fresh Ultralytics ONNX model ($MODEL_NAME)..."
ONNX_MODEL="$REPO_ROOT/models/onnx/${MODEL_NAME}.onnx"
EXPORT_END2END_ARG=""
REF_END2END_ARG="--onnx $ONNX_MODEL"
if [ "$END2END" -eq 1 ]; then
    EXPORT_END2END_ARG="--end2end"
    REF_END2END_ARG="--end2end"
fi

if [ ! -f "$ONNX_MODEL" ]; then
    uv run python tools/export_yolo.py --model "$MODEL_NAME" --output models/onnx --opset 17 $EXPORT_END2END_ARG
fi

echo ">>> Building C++ Library (Release)..."
cd "$REPO_ROOT/cpp"
mkdir -p build && cd build
cmake $CMAKE_ONNX_ARG -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTS=ON ..
make -j$(nproc)

echo ">>> Running C++ Unit Tests..."
ctest --output-on-failure

echo ">>> Running Python Unit Tests..."
cd "$REPO_ROOT"
uv run pytest python/tests/

echo ">>> Generating Ultralytics PyTorch Reference..."
uv run python tests/generate_reference.py --weights "$MODEL_NAME" --assets_dir "$ASSETS_DIR" --output_dir "$RESULTS_DIR/reference" --device "$DEVICE" --threshold "$CONF" --iou "$IOU" $REF_END2END_ARG

echo ">>> Generating Python ONNX results..."
uv run python python/tests/generate_onnx.py --model "$ONNX_MODEL" --input "$ASSETS_DIR" --device "$DEVICE" --output "$RESULTS_DIR/python_onnx" --threshold "$CONF" --iou "$IOU" $VERBOSE_PY_ARG

echo ">>> Generating C++ ONNX results..."
"$REPO_ROOT/cpp/build/tests/generate_onnx" "$ONNX_MODEL" "$ASSETS_DIR" "$DEVICE" "$RESULTS_DIR/cpp_onnx" "$CONF" "$IOU"

echo ">>> Running Accuracy Verification..."
uv run pytest tests/test_equivalence.py --reference "$RESULTS_DIR/reference" --python_onnx "$RESULTS_DIR/python_onnx" --cpp_onnx "$RESULTS_DIR/cpp_onnx"

echo ">>> Generating Summary Report..."
uv run python tests/generate_report.py --results-dir "$RESULTS_DIR" --output "$RESULTS_DIR/accuracy_report.md"

echo ""
echo ">>> All YOLO-ONNX Tests Complete!"
echo "Report saved to: $RESULTS_DIR/accuracy_report.md"
