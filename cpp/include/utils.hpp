#pragma once

#include "detection.h"
#include <cstdint>
#include <expected>
#include <opencv2/opencv.hpp>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace yolo {

/**
 * @brief Error codes returned by YoloUtils and YOLOModel.
 */
enum class YoloError : std::uint8_t {
  InvalidOutputFormat,
  ModelInitFailed,
  InvalidModelMetadata,
  WarmupFailed,
  EmptyImage,
  PreprocessFailed,
  InferenceFailed,
  InvalidOutputs,
  PostprocessFailed,
  FileNotFound,
  SaveFailed
};

/**
 * @brief Supported YOLO ONNX output head layouts.
 */
enum class YoloOutputFormat : std::uint8_t { AUTO, NMS, END2END };

/**
 * @brief Geometry metadata captured during Ultralytics-compatible letterbox.
 */
struct LetterboxInfo {
  float ratio{1.0F};
  float pad_x{0.0F};
  float pad_y{0.0F};
  int input_width{0};
  int input_height{0};
};

/**
 * @brief Value returned by YoloUtils::letterBox().
 */
struct LetterboxResult {
  cv::Mat image;
  LetterboxInfo info;
};

/**
 * @brief Class wrapper for YOLO geometry, NMS, label loading, and rendering
 * utilities.
 */
class YoloUtils {
public:
  [[nodiscard]] static constexpr auto errorToString(YoloError error) noexcept
      -> std::string_view {
    switch (error) {
    case YoloError::InvalidOutputFormat:
      return "Unsupported YOLO output format (expected auto, nms, or end2end)";
    case YoloError::ModelInitFailed:
      return "Failed to initialize YOLO model";
    case YoloError::InvalidModelMetadata:
      return "Invalid YOLO model input metadata";
    case YoloError::WarmupFailed:
      return "YOLO warmup failed";
    case YoloError::EmptyImage:
      return "Input image is empty";
    case YoloError::PreprocessFailed:
      return "YOLO preprocessing failed";
    case YoloError::InferenceFailed:
      return "YOLO inference failed";
    case YoloError::InvalidOutputs:
      return "Invalid YOLO output tensors";
    case YoloError::PostprocessFailed:
      return "YOLO postprocessing failed";
    case YoloError::FileNotFound:
      return "File not found";
    case YoloError::SaveFailed:
      return "Failed to save annotated image";
    }
    return "Unknown YOLO error";
  }

  [[nodiscard]] static auto outputFormatFromString(std::string_view fmt)
      -> std::expected<YoloOutputFormat, YoloError>;
  [[nodiscard]] static auto outputFormatToString(YoloOutputFormat fmt) noexcept
      -> std::string_view;

  [[nodiscard]] static auto
  letterBox(const cv::Mat &image, const cv::Size &target_size,
            const cv::Scalar &pad_color = cv::Scalar(114, 114, 114))
      -> std::expected<LetterboxResult, YoloError>;

  [[nodiscard]] static auto scaleBoxFromLetterbox(float box_x1, float box_y1,
                                                  float box_x2, float box_y2,
                                                  const LetterboxInfo &info,
                                                  int orig_width,
                                                  int orig_height)
      -> cv::Rect2f;

  [[nodiscard]] static auto nmsBoxes(std::span<const cv::Rect2f> boxes,
                                     std::span<const float> scores,
                                     float score_threshold, float iou_threshold)
      -> std::vector<int>;

  [[nodiscard]] static auto loadClassNames(std::string_view path)
      -> std::expected<std::vector<std::string>, YoloError>;

  [[nodiscard]] static auto
  drawDetections(const cv::Mat &image,
                 const std::vector<detectiondata::Detection> &detections,
                 const std::vector<std::string> &class_names = {},
                 double fps = -1.0) -> std::expected<cv::Mat, YoloError>;

  [[nodiscard]] static auto
  saveDetections(const cv::Mat &image,
                 const std::vector<detectiondata::Detection> &detections,
                 std::string_view save_path,
                 const std::vector<std::string> &class_names = {})
      -> std::expected<void, YoloError>;

private:
  [[nodiscard]] static auto classColor(int class_id) -> cv::Scalar;
  [[nodiscard]] static auto toLowerAscii(std::string_view input) -> std::string;

  static constexpr float HALF = 0.5F;
  static constexpr float LETTERBOX_ROUND_MARGIN = 0.1F;
  static constexpr uint32_t KNUTH_HASH_PRIME = 2654435761U;
  static constexpr uint32_t BYTE_MASK = 0xFFU;
  static constexpr uint32_t GREEN_SHIFT = 8U;
  static constexpr uint32_t RED_SHIFT = 16U;
  static constexpr double MASK_BLEND_ALPHA = 0.5;
  static constexpr int BOX_THICKNESS = 2;
  static constexpr double LABEL_FONT_SCALE = 0.55;
  static constexpr int LABEL_PAD_PX = 6;
  static constexpr int LABEL_TEXT_OFFSET_X = 3;
  static constexpr int LABEL_TEXT_OFFSET_Y = 2;
  static constexpr int MAX_CHANNEL_VALUE = 255;
  static constexpr int FPS_ORG_X = 20;
  static constexpr int FPS_ORG_Y = 40;
  static constexpr double FPS_FONT_SCALE = 1.2;
  static constexpr int FPS_THICKNESS = 2;
};

} // namespace yolo
