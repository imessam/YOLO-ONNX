#include "utils.hpp"
#include "detection_cv.hpp"
#include <logger.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <utility>

namespace yolo {

auto YoloUtils::toLowerAscii(std::string_view input) -> std::string {
  std::string out(input);
  std::ranges::transform(out, out.begin(), [](unsigned char chr) -> char {
    return static_cast<char>(std::tolower(chr));
  });
  return out;
}

auto YoloUtils::outputFormatFromString(std::string_view fmt)
    -> std::expected<YoloOutputFormat, YoloError> {
  const std::string lower = toLowerAscii(fmt);
  if (lower == "auto" || lower.empty()) {
    return YoloOutputFormat::AUTO;
  }
  if (lower == "nms") {
    return YoloOutputFormat::NMS;
  }
  if (lower == "end2end" || lower == "nms_free" || lower == "nms-free") {
    return YoloOutputFormat::END2END;
  }
  logger::err("YoloUtils")
      << "Unsupported YOLO output format '" << fmt
      << "'. Expected 'auto', 'nms', or 'end2end'.";
  return std::unexpected(YoloError::InvalidOutputFormat);
}

auto YoloUtils::outputFormatToString(YoloOutputFormat fmt) noexcept
    -> std::string_view {
  switch (fmt) {
  case YoloOutputFormat::AUTO:
    return "auto";
  case YoloOutputFormat::NMS:
    return "nms";
  case YoloOutputFormat::END2END:
    return "end2end";
  }
  return "auto";
}

auto YoloUtils::classColor(int class_id) -> cv::Scalar {
  const auto hash = static_cast<uint32_t>(class_id) * KNUTH_HASH_PRIME;
  return {static_cast<double>(hash & BYTE_MASK),
          static_cast<double>((hash >> GREEN_SHIFT) & BYTE_MASK),
          static_cast<double>((hash >> RED_SHIFT) & BYTE_MASK)};
}

auto YoloUtils::letterBox(const cv::Mat &image, const cv::Size &target_size,
                          const cv::Scalar &pad_color)
    -> std::expected<LetterboxResult, YoloError> {
  if (image.empty()) {
    logger::err("YoloUtils") << "letterBox received empty image";
    return std::unexpected(YoloError::EmptyImage);
  }
  if (target_size.width <= 0 || target_size.height <= 0) {
    logger::err("YoloUtils") << "letterBox received invalid target size";
    return std::unexpected(YoloError::PreprocessFailed);
  }

  const auto orig_w = static_cast<float>(image.cols);
  const auto orig_h = static_cast<float>(image.rows);
  const auto target_w = static_cast<float>(target_size.width);
  const auto target_h = static_cast<float>(target_size.height);

  const float ratio = std::min(target_h / orig_h, target_w / orig_w);
  const int new_unpad_w = static_cast<int>(std::round(orig_w * ratio));
  const int new_unpad_h = static_cast<int>(std::round(orig_h * ratio));

  const float pad_w = (target_w - static_cast<float>(new_unpad_w)) * HALF;
  const float pad_h = (target_h - static_cast<float>(new_unpad_h)) * HALF;

  cv::Mat resized;
  if (image.cols != new_unpad_w || image.rows != new_unpad_h) {
    cv::resize(image, resized, cv::Size(new_unpad_w, new_unpad_h), 0, 0,
               cv::INTER_LINEAR);
  } else {
    resized = image;
  }

  const int top = static_cast<int>(std::round(pad_h - LETTERBOX_ROUND_MARGIN));
  int bottom = static_cast<int>(std::round(pad_h + LETTERBOX_ROUND_MARGIN));
  const int left = static_cast<int>(std::round(pad_w - LETTERBOX_ROUND_MARGIN));
  int right = static_cast<int>(std::round(pad_w + LETTERBOX_ROUND_MARGIN));

  bottom += target_size.height - (new_unpad_h + top + bottom);
  right += target_size.width - (new_unpad_w + left + right);

  LetterboxResult result;
  cv::copyMakeBorder(resized, result.image, top, bottom, left, right,
                     cv::BORDER_CONSTANT, pad_color);

  result.info.ratio = ratio;
  result.info.pad_x = (target_w - (orig_w * ratio)) * HALF;
  result.info.pad_y = (target_h - (orig_h * ratio)) * HALF;
  result.info.input_width = target_size.width;
  result.info.input_height = target_size.height;
  return result;
}

auto YoloUtils::scaleBoxFromLetterbox(float box_x1, float box_y1, float box_x2,
                                      float box_y2, const LetterboxInfo &info,
                                      int orig_width, int orig_height)
    -> cv::Rect2f {
  const float inv_ratio = info.ratio > 0.0F ? (1.0F / info.ratio) : 1.0F;
  const auto max_w = static_cast<float>(orig_width);
  const auto max_h = static_cast<float>(orig_height);

  const float sx1 = std::clamp((box_x1 - info.pad_x) * inv_ratio, 0.0F, max_w);
  const float sy1 = std::clamp((box_y1 - info.pad_y) * inv_ratio, 0.0F, max_h);
  const float sx2 = std::clamp((box_x2 - info.pad_x) * inv_ratio, 0.0F, max_w);
  const float sy2 = std::clamp((box_y2 - info.pad_y) * inv_ratio, 0.0F, max_h);

  return {sx1, sy1, std::max(0.0F, sx2 - sx1), std::max(0.0F, sy2 - sy1)};
}

auto YoloUtils::nmsBoxes(std::span<const cv::Rect2f> boxes,
                         std::span<const float> scores, float score_threshold,
                         float iou_threshold) -> std::vector<int> {
  std::vector<int> indices;
  const size_t num_boxes = boxes.size();
  if (num_boxes == 0 || scores.size() != num_boxes) {
    return indices;
  }

  std::vector<int> sorted;
  sorted.reserve(num_boxes);
  for (size_t idx = 0; idx < num_boxes; ++idx) {
    if (scores[idx] > score_threshold) {
      sorted.push_back(static_cast<int>(idx));
    }
  }
  if (sorted.empty()) {
    return indices;
  }

  std::ranges::sort(sorted, [&scores](int lhs, int rhs) -> bool {
    return scores[lhs] > scores[rhs];
  });

  std::vector<float> areas(num_boxes, 0.0F);
  for (size_t idx = 0; idx < num_boxes; ++idx) {
    areas[idx] =
        std::max(0.0F, boxes[idx].width) * std::max(0.0F, boxes[idx].height);
  }

  std::vector<uint8_t> suppressed(num_boxes, 0);
  for (size_t outer = 0; outer < sorted.size(); ++outer) {
    const int curr = sorted[outer];
    if (suppressed[curr] != 0) {
      continue;
    }
    indices.push_back(curr);

    const auto &box_a = boxes[curr];
    const float x1_max = box_a.x;
    const float y1_max = box_a.y;
    const float x2_max = box_a.x + box_a.width;
    const float y2_max = box_a.y + box_a.height;
    const float area1 = areas[curr];

    for (size_t inner = outer + 1; inner < sorted.size(); ++inner) {
      const int cand = sorted[inner];
      if (suppressed[cand] != 0) {
        continue;
      }

      const auto &box_b = boxes[cand];
      const float ix1 = std::max(x1_max, box_b.x);
      const float iy1 = std::max(y1_max, box_b.y);
      const float ix2 = std::min(x2_max, box_b.x + box_b.width);
      const float iy2 = std::min(y2_max, box_b.y + box_b.height);

      const float inter_w = ix2 - ix1;
      const float inter_h = iy2 - iy1;
      if (inter_w <= 0.0F || inter_h <= 0.0F) {
        continue;
      }

      const float inter = inter_w * inter_h;
      const float union_area = area1 + areas[cand] - inter;
      const float iou = union_area > 0.0F ? (inter / union_area) : 0.0F;
      if (iou > iou_threshold) {
        suppressed[cand] = 1;
      }
    }
  }
  return indices;
}

auto YoloUtils::loadClassNames(std::string_view path)
    -> std::expected<std::vector<std::string>, YoloError> {
  std::vector<std::string> class_names;
  if (path.empty()) {
    return class_names;
  }

  std::ifstream infile{std::string(path)};
  if (!infile) {
    logger::err("YoloUtils") << "Failed to open class names file: " << path;
    return std::unexpected(YoloError::FileNotFound);
  }

  std::string line;
  while (std::getline(infile, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (!line.empty()) {
      class_names.emplace_back(std::move(line));
    }
  }
  return class_names;
}

auto YoloUtils::drawDetections(
    const cv::Mat &image,
    const std::vector<detectiondata::Detection> &detections,
    const std::vector<std::string> &class_names, double fps)
    -> std::expected<cv::Mat, YoloError> {
  if (image.empty()) {
    logger::err("YoloUtils") << "drawDetections received empty image";
    return std::unexpected(YoloError::EmptyImage);
  }

  cv::Mat output = image.clone();
  cv::Mat overlay;
  bool has_masks = false;
  for (const auto &det : detections) {
    if (det.mask.empty()) {
      continue;
    }
    const auto mask_view_res =
        detectiondata::DetectionCv::maskToCvMatView(det.mask);
    if (mask_view_res && mask_view_res->size() == output.size()) {
      if (!has_masks) {
        overlay = output.clone();
        has_masks = true;
      }
      overlay.setTo(classColor(det.class_id), *mask_view_res);
    }
  }
  if (has_masks) {
    cv::addWeighted(overlay, MASK_BLEND_ALPHA, output, 1.0 - MASK_BLEND_ALPHA,
                    0.0, output);
  }

  for (const auto &det : detections) {
    const auto &box = det.box;
    const cv::Scalar color = classColor(det.class_id);

    cv::rectangle(output, cv::Rect(box.x_left, box.y_top, box.width, box.height),
                  color, BOX_THICKNESS);

    std::string label;
    if (det.class_id >= 0 &&
        static_cast<size_t>(det.class_id) < class_names.size()) {
      label = class_names[static_cast<size_t>(det.class_id)];
    } else {
      label = "class_" + std::to_string(det.class_id);
    }

    std::ostringstream stream;
    stream << label << " " << std::fixed << std::setprecision(2) << det.conf;
    const std::string text = stream.str();

    int baseline = 0;
    const cv::Size text_size = cv::getTextSize(
        text, cv::FONT_HERSHEY_SIMPLEX, LABEL_FONT_SCALE, 1, &baseline);
    const int label_top =
        std::max(0, box.y_top - text_size.height - LABEL_PAD_PX);

    cv::rectangle(output, cv::Point(box.x_left, label_top),
                  cv::Point(box.x_left + text_size.width + LABEL_PAD_PX,
                            label_top + text_size.height + LABEL_PAD_PX),
                  color, -1);
    cv::putText(output, text,
                cv::Point(box.x_left + LABEL_TEXT_OFFSET_X,
                          label_top + text_size.height + LABEL_TEXT_OFFSET_Y),
                cv::FONT_HERSHEY_SIMPLEX, LABEL_FONT_SCALE,
                cv::Scalar(MAX_CHANNEL_VALUE, MAX_CHANNEL_VALUE,
                           MAX_CHANNEL_VALUE),
                1, cv::LINE_AA);
  }

  if (fps >= 0.0) {
    std::ostringstream stream;
    stream << "FPS: " << std::fixed << std::setprecision(1) << fps;
    cv::putText(output, stream.str(), cv::Point(FPS_ORG_X, FPS_ORG_Y),
                cv::FONT_HERSHEY_SIMPLEX, FPS_FONT_SCALE,
                cv::Scalar(0, MAX_CHANNEL_VALUE, 0), FPS_THICKNESS);
  }
  return output;
}

auto YoloUtils::saveDetections(
    const cv::Mat &image,
    const std::vector<detectiondata::Detection> &detections,
    std::string_view save_path, const std::vector<std::string> &class_names)
    -> std::expected<void, YoloError> {
  const auto drawn = drawDetections(image, detections, class_names, -1.0);
  if (!drawn) {
    return std::unexpected(drawn.error());
  }

  try {
    const std::filesystem::path out_path(save_path);
    if (out_path.has_parent_path() && !out_path.parent_path().empty()) {
      std::filesystem::create_directories(out_path.parent_path());
    }
    if (!cv::imwrite(std::string(save_path), *drawn)) {
      logger::err("YoloUtils")
          << "Failed to save annotated image to: " << save_path;
      return std::unexpected(YoloError::SaveFailed);
    }
    return {};
  } catch (const std::exception &exc) {
    logger::err("YoloUtils") << "Error saving annotated image to '" << save_path
                             << "': " << exc.what();
    return std::unexpected(YoloError::SaveFailed);
  }
}

} // namespace yolo
