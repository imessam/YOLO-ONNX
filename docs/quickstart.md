# Quick Start

## 1. Export a Fresh Ultralytics Model

No `.onnx` or `.pt` binaries are committed to the repository. Export a fresh model from Ultralytics:

```bash
uv sync --extra export
uv run python tools/export_yolo.py --model yolo11n --output models/onnx --opset 17
```

## 2. Run the Combined Demo

Build and run both the C++ (`yolo_demo`) and Python (`python/demo.py`) demos on `assets/drone_street.jpg`:

```bash
bash demos/run_demo.sh -d cpu -o /path/to/onnxruntime
```

Options:

| Option | Default | Description |
| :--- | :--- | :--- |
| `-d <cpu\|gpu>` | `cpu` | Target execution device |
| `-m <path>` | auto-discover | Path to ONNX model |
| `-l <path>` | `assets/coco.names` | Newline-delimited class names file |
| `-i <path>` | `assets/drone_street.jpg` | Input image path |
| `-o <path>` | auto | ONNX Runtime SDK root directory |

## 3. C++ Inference

=== "CLI Example"

    ```bash
    ./cpp/build/examples/yolo_image_inference \
      --model models/onnx/yolo11n.onnx \
      --labels assets/coco.names \
      --image assets/drone_street.jpg \
      --device cpu \
      --output output/yolo_cpp.jpg
    ```

=== "Library API"

    ```cpp
    #include "yolo_model.hpp"
    #include <opencv2/opencv.hpp>

    yolo::YOLOModel model("models/onnx/yolo11n.onnx", "cpu",
                          yolo::Provider::AUTO, "", "assets/coco.names");

    cv::Mat image = cv::imread("assets/drone_street.jpg");
    std::vector<detectiondata::Detection> detections;
    yolo::Timings timings;

    model.predict(image, detections, timings);
    model.saveDetections(image, detections, "output/yolo_cpp.jpg");
    ```

## 4. Python Inference

=== "CLI Script"

    ```bash
    uv run python python/inference.py \
      --model models/onnx/yolo11n.onnx \
      --labels assets/coco.names \
      --image assets/drone_street.jpg \
      --device cpu \
      --output output/yolo_py.jpg
    ```

=== "Python API"

    ```python
    from modules.model import YOLOModel

    model = YOLOModel(
        "models/onnx/yolo11n.onnx",
        device="cpu",
        labels_path="assets/coco.names",
    )
    detections, timings = model.predict("assets/drone_street.jpg")
    model.save_detections("assets/drone_street.jpg", detections, "output/yolo_py.jpg")
    ```

## 5. Run Validation & Equivalence Tests

```bash
bash tests/run_tests.sh -d cpu -o /path/to/onnxruntime
```
