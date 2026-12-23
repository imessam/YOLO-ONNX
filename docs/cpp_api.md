# C++ API Reference

The C++20 library lives in `cpp/` and exposes the `yolo` namespace. Detection structures come from the shared header-only `libs/DetectionData` library (`detectiondata` namespace), which is OpenCV-free by default with an optional `detection_cv.hpp` bridge.

---

## Namespace: `detectiondata` (`libs/DetectionData`)

```cpp
namespace detectiondata {

struct BoundingBox {
  int x_left{0};
  int y_top{0};
  int width{0};
  int height{0};
};

struct NormalizedBoundingBox {
  float x_left{0.0F};
  float y_top{0.0F};
  float width{0.0F};
  float height{0.0F};
};

struct Mask {
  int width{0};
  int height{0};
  std::vector<std::uint8_t> data; // Row-major H x W (0 or 255)
  [[nodiscard]] auto empty() const noexcept -> bool;
};

struct Detection {
  BoundingBox box;
  NormalizedBoundingBox normalized_box;
  float conf{0.0F};
  int class_id{-1};
  int track_id{-1};
  bool is_tracked{false};
  Mask mask;
};

} // namespace detectiondata
```

---

## Namespace: `yolo`

### `Provider` & `YoloOutputFormat`

```cpp
enum class Provider : std::uint8_t { AUTO, TensorRT, CUDA, CPU };
enum class YoloOutputFormat : std::uint8_t { AUTO, NMS, END2END };

[[nodiscard]] auto providerFromString(std::string_view provider) -> Provider;
[[nodiscard]] auto providerToString(Provider provider) -> std::string_view;
[[nodiscard]] auto outputFormatFromString(std::string_view fmt) -> YoloOutputFormat;
[[nodiscard]] auto outputFormatToString(YoloOutputFormat fmt) -> std::string_view;
```

### `Timings`

```cpp
struct Timings {
  float preprocess = 0.0F;
  float ort_run = 0.0F;
  float postprocess = 0.0F;
  float total = 0.0F;
};
```

### Class: `YOLOModel`

**Header:** `cpp/include/yolo_model.hpp`

```cpp
explicit YOLOModel(std::string_view model_path,
                   std::string_view device = "gpu",
                   Provider provider = Provider::AUTO,
                   std::string_view trt_cache_path = "",
                   std::string_view labels_path = "",
                   YoloOutputFormat output_format = YoloOutputFormat::AUTO);

void predict(const cv::Mat &image,
             std::vector<detectiondata::Detection> &detections,
             Timings &timings,
             float confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD, // 0.25F
             float iou_threshold = DEFAULT_IOU_THRESHOLD,               // 0.45F
             int max_number_boxes = DEFAULT_MAX_NUMBER_BOXES);          // 300

void saveDetections(const cv::Mat &image,
                    const std::vector<detectiondata::Detection> &detections,
                    const std::string &save_path) const;

static void saveDetections(const cv::Mat &image,
                           const std::vector<detectiondata::Detection> &detections,
                           const std::string &save_path,
                           const std::vector<std::string> &class_names);

[[nodiscard]] auto getActiveProvider() const -> std::string;
[[nodiscard]] auto getClassNames() const -> const std::vector<std::string> &;
```

### Class: `OnnxRuntimeSession`

**Header:** `cpp/include/onnx_runtime.hpp`

```cpp
explicit OnnxRuntimeSession(std::string_view model_path,
                            std::string_view device = "gpu",
                            Provider try_provider = Provider::AUTO,
                            std::string_view trt_cache_path = "");
```

Supports shared process-wide `Ort::Env`, TensorRT FP16 engine caching (auto-creating `trt_cache_path`), dynamic-batch/dynamic-shape safe warmup, and full IEEE-754 FP16 input/output conversion via `cv::convertFp16`.

---

## Logging

Automatically links external [`imessam/Logger`](https://github.com/imessam/Logger) when installed (`find_package(Logger QUIET)`) or fetched (`-DFETCH_EXTERNAL_LOGGER=ON`), falling back to a thread-safe header-only `logger.hpp` adapter.

---

## CMake Options

| Option | Default | Description |
|--------|---------|-------------|
| `ENABLE_TESTS` | `OFF` | Build C++ GTest suites (`test_utils`, `test_model`) |
| `ENABLE_BENCHMARKS` | `ON` | Build `yolo_benchmark` executable |
| `ENABLE_EXAMPLES` | `ON` | Build `yolo_image_inference`, `yolo_video_inference`, and `yolo_demo` |
| `USE_EXTERNAL_LOGGER` | `ON` | Use installed `imessam/Logger` if found |
| `FETCH_EXTERNAL_LOGGER` | `OFF` | Fetch `imessam/Logger` via `FetchContent` when missing |
| `ENABLE_CLANG_TIDY` | `OFF` | Enable opt-in `clang-tidy` checks (never runs `--fix`) |
| `ONNXRUNTIME_ROOT_DIR` | auto | Path to ONNX Runtime SDK |
