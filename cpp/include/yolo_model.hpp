#pragma once

#include "detection.h"
#include "onnx_runtime.hpp"
#include "utils.hpp"
#include <cstdint>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace yolo {

constexpr float DEFAULT_CONFIDENCE_THRESHOLD = 0.25F;
constexpr float DEFAULT_IOU_THRESHOLD = 0.45F;
constexpr int DEFAULT_MAX_NUMBER_BOXES = 300;
constexpr int DEFAULT_INPUT_SIZE = 640;

/**
 * @brief Supported YOLO ONNX output head layouts.
 *
 * - AUTO: detect automatically from output tensor shape.
 * - NMS: [1, 4+C, N] (channels-first YOLOv8/11/12) or [1, N, 4+C].
 * - END2END: [1, N, 6] NMS-free [x1, y1, x2, y2, score, class_id] (YOLOv10/26).
 */
enum class YoloOutputFormat : std::uint8_t { AUTO, NMS, END2END };

[[nodiscard]] auto outputFormatFromString(std::string_view fmt)
    -> YoloOutputFormat;
[[nodiscard]] auto outputFormatToString(YoloOutputFormat fmt)
    -> std::string_view;

struct Timings {
  float preprocess = 0.0F;
  float ort_run = 0.0F;
  float postprocess = 0.0F;
  float total = 0.0F;
};

/**
 * @brief High-level class for YOLO ONNX model inference.
 */
class YOLOModel {
public:
  explicit YOLOModel(std::string_view model_path,
                     std::string_view device = "gpu",
                     Provider provider = Provider::AUTO,
                     std::string_view trt_cache_path = "",
                     std::string_view labels_path = "",
                     YoloOutputFormat output_format = YoloOutputFormat::AUTO);

  void warmup();

  /**
   * @brief Run model inference and populate detectiondata::Detection results.
   * @note Thread-safe for concurrent calls on the same instance.
   */
  void predict(const cv::Mat &image,
               std::vector<detectiondata::Detection> &detections,
               Timings &timings,
               float confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD,
               float iou_threshold = DEFAULT_IOU_THRESHOLD,
               int max_number_boxes = DEFAULT_MAX_NUMBER_BOXES) const;

  void saveDetections(const cv::Mat &image,
                      const std::vector<detectiondata::Detection> &detections,
                      const std::string &save_path) const;

  static void
  saveDetections(const cv::Mat &image,
                 const std::vector<detectiondata::Detection> &detections,
                 const std::string &save_path,
                 const std::vector<std::string> &class_names);

  [[nodiscard]] auto getActiveProvider() const -> std::string;
  [[nodiscard]] auto getClassNames() const -> const std::vector<std::string> &;

private:
  void preprocess(const cv::Mat &image, cv::Mat &output,
                  LetterboxInfo &info) const;

  void postProcess(const std::vector<cv::Mat> &outputs,
                   const LetterboxInfo &info, int origin_height,
                   int origin_width,
                   std::vector<detectiondata::Detection> &detections,
                   float confidence_threshold, float iou_threshold,
                   int max_number_boxes) const;

  static void
  postprocessEnd2End(const cv::Mat &raw, const LetterboxInfo &info,
                     int origin_height, int origin_width,
                     std::vector<detectiondata::Detection> &detections,
                     float confidence_threshold, int max_number_boxes);

  static void postprocessNms(const cv::Mat &raw, const LetterboxInfo &info,
                             int origin_height, int origin_width,
                             std::vector<detectiondata::Detection> &detections,
                             float confidence_threshold, float iou_threshold,
                             int max_number_boxes);

  std::string my_name_ = "YOLOModel";
  std::unique_ptr<OnnxRuntimeSession> ort_session_;
  int input_channels_{3};
  int input_height_{DEFAULT_INPUT_SIZE};
  int input_width_{DEFAULT_INPUT_SIZE};
  YoloOutputFormat output_format_{YoloOutputFormat::AUTO};
  std::vector<std::string> class_names_;

  static constexpr float NMS_CLASS_OFFSET = 7680.0F;
  static constexpr float PIXEL_SCALE = 1.0F / 255.0F;
  static constexpr float HALF = 0.5F;
  static constexpr size_t RGB_CHANNELS = 3U;
  static constexpr int BOX_COORD_COUNT = 4;
  static constexpr int MIN_NMS_ATTRS = 5;
  static constexpr int END2END_COLS = 6;
  static constexpr size_t END2END_SCORE_IDX = 4U;
  static constexpr size_t END2END_CLASS_IDX = 5U;
  static constexpr size_t TENSOR_DIMS_4D = 4U;
};

} // namespace yolo
