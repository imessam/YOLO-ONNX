#!/bin/bash
set -e

DEVICE="cpu"
MODEL_PATH=""
LABELS_PATH=""
IMAGE_PATH=""
ONNX_ROOT=""

usage() {
    echo "Usage: ./demos/run_demo.sh [OPTIONS]"
    echo "  -d <cpu|gpu>   Device (default: cpu)"
    echo "  -m <path>      Path to ONNX model (auto-discovered in models/ if omitted)"
    echo "  -l <path>      Path to class labels file (default: assets/coco.names)"
    echo "  -i <path>      Path to input image (default: assets/drone_street.jpg)"
    echo "  -o <path>      ONNX Runtime root directory (optional)"
    echo "  -h             Show help"
    exit 0
}

while getopts "d:m:l:i:o:h" opt; do
    case "$opt" in
        d) DEVICE=$OPTARG ;;
        m) MODEL_PATH=$OPTARG ;;
        l) LABELS_PATH=$OPTARG ;;
        i) IMAGE_PATH=$OPTARG ;;
        o) ONNX_ROOT=$OPTARG ;;
        h) usage ;;
        *) usage ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ -z "$IMAGE_PATH" ]; then
    IMAGE_PATH="$REPO_ROOT/assets/drone_street.jpg"
fi

if [ -z "$LABELS_PATH" ]; then
    LABELS_PATH="$REPO_ROOT/assets/coco.names"
fi

if [ -z "$MODEL_PATH" ]; then
    MODEL_PATH=$(find "$REPO_ROOT/models" -type f -name "yolo11n*.onnx" ! -name "*fp16*" 2>/dev/null | sort | head -n 1)
    if [ -z "$MODEL_PATH" ]; then
        MODEL_PATH=$(find "$REPO_ROOT/models" -type f -name "*.onnx" 2>/dev/null | sort | head -n 1)
    fi
fi

if [ -z "$MODEL_PATH" ] || [ ! -f "$MODEL_PATH" ]; then
    echo "Error: No ONNX model found under models/. Export one with tools/export_yolo.py or pass -m <model.onnx>."
    exit 1
fi

CMAKE_ONNX_ARG=""
if [ -n "$ONNX_ROOT" ]; then
    if [[ ! "$ONNX_ROOT" = /* ]]; then
        ONNX_ROOT="$REPO_ROOT/$ONNX_ROOT"
    fi
    CMAKE_ONNX_ARG="-DONNXRUNTIME_ROOT_DIR=$ONNX_ROOT"
fi

if [ ! -x "$REPO_ROOT/cpp/build/examples/yolo_demo" ]; then
    echo ">>> Building yolo_demo..."
    cmake -S "$REPO_ROOT/cpp" -B "$REPO_ROOT/cpp/build" -DCMAKE_BUILD_TYPE=Release -DENABLE_EXAMPLES=ON $CMAKE_ONNX_ARG
    cmake --build "$REPO_ROOT/cpp/build" --target yolo_demo -j$(nproc)
fi

mkdir -p "$REPO_ROOT/output"

echo ">>> Running C++ demo..."
"$REPO_ROOT/cpp/build/examples/yolo_demo" "$MODEL_PATH" "$LABELS_PATH" "$IMAGE_PATH" "$DEVICE" "$REPO_ROOT/output/demo_yolo_cpp.jpg"

echo ""
echo ">>> Running Python demo..."
uv run python "$REPO_ROOT/python/demo.py" --model "$MODEL_PATH" --labels "$LABELS_PATH" --image "$IMAGE_PATH" --device "$DEVICE" --output "$REPO_ROOT/output/demo_yolo_py.jpg"
