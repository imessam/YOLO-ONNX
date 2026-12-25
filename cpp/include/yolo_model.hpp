#pragma once

#include "detection.h"
#include "onnx_runtime.hpp"
#include "utils.hpp"
#include <cstdint>
#include <expected>
#include <memory>
#include <opencv2/opencv.hpp>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace yolo {

struct Timings {
  float preprocess = 0.0F;
  float ort_run = 0.0F;
  float postprocess = 0.0F;
  float total = 0.0F;
};

/**
 * @brief Value returned by YOLOModel::predict().
 */
struct PredictionResult {
  std::vector<detectiondata::Detection> detections;
  Timings timings;
};

/**
 * @brief High-level class for YOLO ONNX model inference.
 *
 * Uses C++23 std::expected with YoloError for all fallible operations, zero
 * exceptions in the public API, and zero mutable output parameters.
 */
class YOLOModel {
private:
  struct PrivateTag {};

  struct PreprocessResult {
    cv::Mat tensor;
    LetterboxInfo info;
  };

  struct BestPred {
    float center_x{0.0F};
    float center_y{0.0F};
    float box_w{0.0F};
    float box_h{0.0F};
    float best_score{0.0F};
    int best_cls{-1};
  };

public:
  static constexpr float DEFAULT_CONFIDENCE_THRESHOLD = 0.25F;
  static constexpr float DEFAULT_IOU_THRESHOLD = 0.45F;
  static constexpr int DEFAULT_MAX_NUMBER_BOXES = 300;
  static constexpr int DEFAULT_INPUT_SIZE = 640;

  explicit YOLOModel(PrivateTag /*tag*/, YoloOutputFormat output_format);

  [[nodiscard]] static auto
  create(std::string_view model_path, std::string_view device = "gpu",
         Provider provider = Provider::AUTO,
         std::string_view trt_cache_path = "",
         std::string_view labels_path = "",
         YoloOutputFormat output_format = YoloOutputFormat::AUTO)
      -> std::expected<std::unique_ptr<YOLOModel>, YoloError>;

  [[nodiscard]] auto warmup() -> std::expected<void, YoloError>;

  [[nodiscard]] auto predict(
      const cv::Mat &image,
      float confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD,
      float iou_threshold = DEFAULT_IOU_THRESHOLD,
      int max_number_boxes = DEFAULT_MAX_NUMBER_BOXES) const
      -> std::expected<PredictionResult, YoloError>;

  [[nodiscard]] auto saveDetections(
      const cv::Mat &image,
      const std::vector<detectiondata::Detection> &detections,
      std::string_view save_path) const -> std::expected<void, YoloError>;

  [[nodiscard]] static auto saveDetections(
      const cv::Mat &image,
      const std::vector<detectiondata::Detection> &detections,
      std::string_view save_path,
      const std::vector<std::string> &class_names)
      -> std::expected<void, YoloError>;

  [[nodiscard]] auto getActiveProvider() const -> std::string;
  [[nodiscard]] auto getClassNames() const -> const std::vector<std::string> &;

private:
  [[nodiscard]] auto init(std::string_view model_path, std::string_view device,
                          Provider provider, std::string_view trt_cache_path,
                          std::string_view labels_path)
      -> std::expected<void, YoloError>;

  [[nodiscard]] auto preprocess(const cv::Mat &image) const
      -> std::expected<PreprocessResult, YoloError>;

  [[nodiscard]] auto postProcess(const std::vector<cv::Mat> &outputs,
                                 const LetterboxInfo &info, int origin_height,
                                 int origin_width, float confidence_threshold,
                                 float iou_threshold,
                                 int max_number_boxes) const
      -> std::expected<std::vector<detectiondata::Detection>, YoloError>;

  [[nodiscard]] static auto postprocessEnd2End(const cv::Mat &raw,
                                               const LetterboxInfo &info,
                                               int origin_height,
                                               int origin_width,
                                               float confidence_threshold,
                                               int max_number_boxes)
      -> std::expected<std::vector<detectiondata::Detection>, YoloError>;

  [[nodiscard]] static auto postprocessNms(const cv::Mat &raw,
                                           const LetterboxInfo &info,
                                           int origin_height, int origin_width,
                                           float confidence_threshold,
                                           float iou_threshold,
                                           int max_number_boxes)
      -> std::vector<detectiondata::Detection>;

  [[nodiscard]] static auto makeDetectionFromRect(const cv::Rect2f &box_f,
                                                  float score, int class_id,
                                                  int orig_width,
                                                  int orig_height)
      -> detectiondata::Detection;

  [[nodiscard]] static auto extractBestChannelsFirst(std::span<const float> base,
                                                     int pred_idx,
                                                     int num_preds,
                                                     int num_classes,
                                                     int coord_count)
      -> BestPred;

  [[nodiscard]] static auto extractBestChannelsLast(std::span<const float> row,
                                                    int num_classes,
                                                    int coord_count)
      -> BestPred;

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
