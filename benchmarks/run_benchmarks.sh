#!/bin/bash
set -e

ITERATIONS=10
COOLDOWN_SECONDS=2
SLEEP_PER_IMAGE=0.1
VERBOSE=0
DEVICE_MODE="all"
MODEL_PATH=""
RESULTS_DIR_OVERRIDE=""
ONNX_ROOT=""

usage() {
    echo "Usage: ./benchmarks/run_benchmarks.sh [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -n <int>    Number of iterations (default: 10)"
    echo "  -c <float>  Cooldown seconds between benchmarks (default: 2)"
    echo "  -s <float>  Sleep per image iteration (default: 0.1)"
    echo "  -d <mode>   Devices to benchmark: cpu, gpu, or all (default: all)"
    echo "  -m <path>   Benchmark a single ONNX model (default: discover all in models/)"
    echo "  -r <dir>    Custom results output directory (default: benchmarks/results)"
    echo "  -o <path>   ONNX Runtime root directory (optional)"
    echo "  -v          Enable verbose per-iteration logging"
    echo "  -h          Show this help message"
    echo ""
    echo "Example:"
    echo "  ./benchmarks/run_benchmarks.sh -d cpu -n 5 -c 0 -s 0 -v"
    exit 0
}

while getopts "n:c:s:d:m:r:o:vh" opt; do
    case "$opt" in
        n) ITERATIONS=$OPTARG ;;
        c) COOLDOWN_SECONDS=$OPTARG ;;
        s) SLEEP_PER_IMAGE=$OPTARG ;;
        d) DEVICE_MODE=$OPTARG ;;
        m) MODEL_PATH=$OPTARG ;;
        r) RESULTS_DIR_OVERRIDE=$OPTARG ;;
        o) ONNX_ROOT=$OPTARG ;;
        v) VERBOSE=1 ;;
        h) usage ;;
        *) usage ;;
    esac
done

case "$DEVICE_MODE" in
    cpu|gpu|all) ;;
    *) echo "Error: -d must be 'cpu', 'gpu', or 'all' (got '$DEVICE_MODE')"; exit 1 ;;
esac

MODELS_DIR="models"
IMAGES_DIR="benchmarks/assets/images"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH_DIR="$REPO_ROOT/benchmarks"
if [ -n "$RESULTS_DIR_OVERRIDE" ]; then
    RESULTS_DIR="$RESULTS_DIR_OVERRIDE"
else
    RESULTS_DIR="$BENCH_DIR/results"
fi

CMAKE_ONNX_ARG=""
if [ -n "$ONNX_ROOT" ]; then
    if [[ ! "$ONNX_ROOT" = /* ]]; then
        ONNX_ROOT="$REPO_ROOT/$ONNX_ROOT"
    fi
    CMAKE_ONNX_ARG="-DONNXRUNTIME_ROOT_DIR=$ONNX_ROOT"
fi

VERBOSE_PY_ARG=""
VERBOSE_CPP_ARG=""
if [ "$VERBOSE" -eq 1 ]; then
    VERBOSE_PY_ARG="--verbose"
    VERBOSE_CPP_ARG="verbose"
fi

echo ">>> Cleaning old results in $RESULTS_DIR..."
rm -rf "$RESULTS_DIR"
mkdir -p "$RESULTS_DIR"

echo ">>> Syncing Python environment..."
cd "$REPO_ROOT"
uv sync --extra export

echo ">>> Starting Benchmarks ($DEVICE_MODE, $ITERATIONS iterations)..."

MODELS=()
if [ -n "$MODEL_PATH" ]; then
    if [[ ! "$MODEL_PATH" = /* ]]; then
        MODEL_PATH="$REPO_ROOT/$MODEL_PATH"
    fi
    MODELS=("$MODEL_PATH")
else
    if [ ! -d "$REPO_ROOT/$MODELS_DIR" ] || [ -z "$(find "$REPO_ROOT/$MODELS_DIR" -type f -name '*.onnx' 2>/dev/null)" ]; then
        echo "0 >>> No ONNX models found in $MODELS_DIR. Exporting fresh yolo11n.onnx via Ultralytics..."
        uv run python tools/export_yolo.py --model yolo11n --output models/onnx --opset 17
    else
        echo "OK: ONNX models already exist in $MODELS_DIR"
    fi
    mapfile -t MODELS < <(find "$MODELS_DIR" -type f -name '*.onnx' | sort)
fi

if [ "${#MODELS[@]}" -eq 0 ]; then
    echo "Error: No ONNX models available to benchmark."
    exit 1
fi

echo "2 >>> Building C++ Benchmark (Release)..."
cmake -S "$REPO_ROOT/cpp" -B "$REPO_ROOT/cpp/build" \
    -DCMAKE_BUILD_TYPE=Release -DENABLE_BENCHMARKS=ON $CMAKE_ONNX_ARG
cmake --build "$REPO_ROOT/cpp/build" --target yolo_benchmark -j$(nproc)

echo "3 >>> Models to benchmark (${#MODELS[@]}):"
for model in "${MODELS[@]}"; do
    echo "  - $(basename "$model")"
done

DEVICES=()
if [ "$DEVICE_MODE" = "all" ] || [ "$DEVICE_MODE" = "cpu" ]; then
    DEVICES+=("cpu")
fi
if [ "$DEVICE_MODE" = "all" ] || [ "$DEVICE_MODE" = "gpu" ]; then
    DEVICES+=("gpu")
fi

test_inputs=("images:$IMAGES_DIR")

for model_path in "${MODELS[@]}"; do
    model_name=$(basename "$model_path" .onnx)
    if [[ ! "$model_path" = /* ]]; then
        abs_model_path="$REPO_ROOT/$model_path"
    else
        abs_model_path="$model_path"
    fi
    echo ""
    echo "========================================="
    echo "Benchmarking Model: $model_name"
    echo "========================================="

    for test in "${test_inputs[@]}"; do
        type="${test%%:*}"
        path="${test#*:}"

        for dev in "${DEVICES[@]}"; do
            if [ "$COOLDOWN_SECONDS" != "0" ]; then
                echo ">>> Resting for $COOLDOWN_SECONDS seconds..."
                sleep "$COOLDOWN_SECONDS"
            fi
            echo "4 >>> Running Python $type Benchmark (${dev^^})..."
            uv run python "$REPO_ROOT/python/benchmarks/benchmark.py" \
                --model "$abs_model_path" \
                --input "$REPO_ROOT/$path" \
                --device "$dev" \
                --iterations "$ITERATIONS" \
                --sleep-per-image "$SLEEP_PER_IMAGE" \
                $VERBOSE_PY_ARG \
                --output "$RESULTS_DIR/python_${dev}_${type}_${model_name}.json"

            if [ "$COOLDOWN_SECONDS" != "0" ]; then
                echo ">>> Resting for $COOLDOWN_SECONDS seconds..."
                sleep "$COOLDOWN_SECONDS"
            fi
            echo "4 >>> Running C++ $type Benchmark (${dev^^})..."
            (
                cd "$RESULTS_DIR"
                "$REPO_ROOT/cpp/build/benchmarks/yolo_benchmark" \
                    "$abs_model_path" "$REPO_ROOT/$path" "$dev" \
                    "$ITERATIONS" "$SLEEP_PER_IMAGE" $VERBOSE_CPP_ARG
                mv "benchmark_cpp_${dev}.json" "${RESULTS_DIR}/cpp_${dev}_${type}_${model_name}.json"
            )
        done
    done
done

echo "5 >>> Generating Results Report..."
uv run python "$BENCH_DIR/generate_report.py" --results-dir "$RESULTS_DIR" --output "$RESULTS_DIR/results.md"

echo ""
echo ">>> All Benchmarks Complete!"
echo "Results saved to: $RESULTS_DIR/"
echo "Report saved to: $RESULTS_DIR/results.md"
