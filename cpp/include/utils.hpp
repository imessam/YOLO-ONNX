#pragma once

#include "detection.h"
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace yolo {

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
 * @brief Resize and pad an image while preserving aspect ratio (Ultralytics style).
 */
void letterBox(const cv::Mat &image, cv::Mat &out_image,
               const cv::Size &target_size, LetterboxInfo &info,
               const cv::Scalar &pad_color = cv::Scalar(114, 114, 114));

/**
 * @brief Map a box from letterboxed input coordinates to original image space in float.
 *
 * Returns cv::Rect2f(x_left, y_top, width, height) clamped to [0, orig_w] x [0, orig_h].
 */
[[nodiscard]] auto scaleBoxFromLetterbox(float box_x1, float box_y1,
                                         float box_x2, float box_y2,
                                         const LetterboxInfo &info,
                                         int orig_width, int orig_height)
    -> cv::Rect2f;

/**
 * @brief Non-Maximum Suppression operating on floating-point xywh boxes.
 */
void nmsBoxes(const std::vector<cv::Rect2f> &boxes,
              const std::vector<float> &scores, float score_threshold,
              float iou_threshold, std::vector<int> &indices);

/**
 * @brief Load newline-delimited class names from disk.
 */
[[nodiscard]] auto loadClassNames(const std::string &path)
    -> std::vector<std::string>;

/**
 * @brief Draw bounding boxes, optional masks, class labels, and FPS overlay.
 */
void drawDetections(const cv::Mat &image,
                    const std::vector<detectiondata::Detection> &detections,
                    cv::Mat &output,
                    const std::vector<std::string> &class_names = {},
                    double fps = -1.0);

} // namespace yolo
