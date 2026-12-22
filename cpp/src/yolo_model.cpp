#include "yolo_model.hpp"
#include "logger.hpp"
#include <algorithm>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <stdexcept>

namespace yolo {

namespace {

constexpr float kNmsClassOffset = 7680.0F;

auto toLowerAscii(std::string_view sv) -> std::string {
  std::string out(sv);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return out;
}

auto makeDetectionFromRect(const cv::Rect2f &box_f, float score, int class_id,
                           int orig_width, int orig_height)
    -> detectiondata::Detection {
  detectiondata::Detection det;
  det.conf = score;
  det.class_id = class_id;

  const float inv_w = orig_width > 0 ? (1.0F / static_cast<float>(orig_width)) : 0.0F;
  const float inv_h = orig_height > 0 ? (1.0F / static_cast<float>(orig_height)) : 0.0F;

  det.normalized_box = detectiondata::NormalizedBoundingBox(
      box_f.x * inv_w, box_f.y * inv_h, box_f.width * inv_w,
      box_f.height * inv_h);
  det.box = detectiondata::BoundingBox(
      static_cast<int>(std::round(box_f.x)),
      static_cast<int>(std::round(box_f.y)),
      static_cast<int>(std::round(box_f.width)),
      static_cast<int>(std::round(box_f.height)));
  return det;
}

} // namespace

auto outputFormatFromString(std::string_view fmt) -> YoloOutputFormat {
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
  throw std::invalid_argument("Unsupported YOLO output format '" +
                              std::string(fmt) +
                              "'. Expected 'auto', 'nms', or 'end2end'.");
}

auto outputFormatToString(YoloOutputFormat fmt) -> std::string_view {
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

YOLOModel::YOLOModel(std::string_view model_path, std::string_view device,
                     Provider provider, std::string_view trt_cache_path,
                     std::string_view labels_path,
                     YoloOutputFormat output_format)
    : output_format_(output_format) {
  logger::info(my_name_) << "Initializing YOLO model...";

  ort_session_ = std::make_unique<OnnxRuntimeSession>(model_path, device,
                                                      provider, trt_cache_path);

  const auto input_shape = ort_session_->getInputShape();
  if (input_shape.size() != 4) {
    throw std::runtime_error(
        "Model input must have 4D NCHW shape, got " +
        shape_to_string(input_shape));
  }

  input_channels_ = (input_shape[1] > 0) ? static_cast<int>(input_shape[1]) : 3;
  input_height_ = (input_shape[2] > 0) ? static_cast<int>(input_shape[2])
                                       : DEFAULT_INPUT_SIZE;
  input_width_ = (input_shape[3] > 0) ? static_cast<int>(input_shape[3])
                                      : DEFAULT_INPUT_SIZE;

  if (!labels_path.empty()) {
    class_names_ = loadClassNames(std::string(labels_path));
    logger::info(my_name_) << "Loaded " << class_names_.size()
                           << " class names from " << labels_path;
  }

  logger::info(my_name_) << "Model resolution: " << input_width_ << "x"
                         << input_height_ << " (C=" << input_channels_
                         << ", format=" << outputFormatToString(output_format_)
                         << ")";

  warmup();
}

void YOLOModel::warmup() { ort_session_->warmup(); }

auto YOLOModel::getActiveProvider() const -> std::string {
  return ort_session_->getActiveProvider();
}

auto YOLOModel::getClassNames() const -> const std::vector<std::string> & {
  return class_names_;
}

void YOLOModel::preprocess(const cv::Mat &image, cv::Mat &output,
                           LetterboxInfo &info) const {
  if (image.empty()) {
    throw std::invalid_argument("Input image is empty");
  }

  cv::Mat rgb;
  if (image.channels() == 3) {
    cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);
  } else if (image.channels() == 4) {
    cv::cvtColor(image, rgb, cv::COLOR_BGRA2RGB);
  } else if (image.channels() == 1) {
    cv::cvtColor(image, rgb, cv::COLOR_GRAY2RGB);
  } else {
    throw std::invalid_argument("Unsupported input image channel count");
  }

  cv::Mat letterboxed;
  letterBox(rgb, letterboxed, cv::Size(input_width_, input_height_), info);

  const int plane_size = input_height_ * input_width_;
  int dims[] = {1, input_channels_, input_height_, input_width_};
  output.create(4, dims, CV_32F);
  float *out_ptr = output.ptr<float>();

  constexpr float kScale = 1.0F / 255.0F;

  if (input_channels_ == 1) {
    cv::Mat gray;
    cv::cvtColor(letterboxed, gray, cv::COLOR_RGB2GRAY);
    cv::Mat plane(input_height_, input_width_, CV_32F, out_ptr);
    gray.convertTo(plane, CV_32F, kScale);
    return;
  }

  // Single-pass HWC uint8 RGB -> CHW float32 [0, 1] directly into `output`
  float *r_dst = out_ptr;
  float *g_dst = out_ptr + plane_size;
  float *b_dst = out_ptr + 2 * plane_size;

  for (int y = 0; y < input_height_; ++y) {
    const auto *row = letterboxed.ptr<uint8_t>(y);
    const int row_offset = y * input_width_;
    for (int x = 0; x < input_width_; ++x) {
      const int dst_idx = row_offset + x;
      const int src_idx = 3 * x;
      r_dst[dst_idx] = static_cast<float>(row[src_idx + 0]) * kScale;
      g_dst[dst_idx] = static_cast<float>(row[src_idx + 1]) * kScale;
      b_dst[dst_idx] = static_cast<float>(row[src_idx + 2]) * kScale;
    }
  }
}

void YOLOModel::postProcess(const std::vector<cv::Mat> &outputs,
                            const LetterboxInfo &info, int origin_height,
                            int origin_width,
                            std::vector<detectiondata::Detection> &detections,
                            float confidence_threshold, float iou_threshold,
                            int max_number_boxes) const {
  detections.clear();
  if (max_number_boxes <= 0 || outputs.empty()) {
    return;
  }

  cv::Mat raw = outputs[0];
  if (raw.dims == 3) {
    raw = raw.reshape(1, {raw.size[1], raw.size[2]});
  } else if (raw.dims != 2) {
    throw std::runtime_error("Expected 2D or 3D YOLO output tensor");
  }

  if (raw.rows <= 0 || raw.cols <= 0) {
    return;
  }

  // Determine layout
  YoloOutputFormat fmt = output_format_;
  if (fmt == YoloOutputFormat::AUTO) {
    if (raw.cols == 6 && raw.rows != 6) {
      fmt = YoloOutputFormat::END2END;
    } else {
      fmt = YoloOutputFormat::NMS;
    }
  }

  // End-to-end NMS-free layout: [N, 6] = [x1, y1, x2, y2, score, class_id]
  if (fmt == YoloOutputFormat::END2END) {
    if (raw.cols < 6) {
      throw std::runtime_error(
          "END2END YOLO output expects at least 6 columns per detection");
    }

    struct RawEnd2End {
      float x1, y1, x2, y2, score;
      int class_id;
    };
    std::vector<RawEnd2End> kept;
    kept.reserve(static_cast<size_t>(raw.rows));

    for (int i = 0; i < raw.rows; ++i) {
      const float *row = raw.ptr<float>(i);
      const float score = row[4];
      if (score > confidence_threshold) {
        kept.push_back({row[0], row[1], row[2], row[3], score,
                        static_cast<int>(std::round(row[5]))});
      }
    }

    std::sort(kept.begin(), kept.end(),
              [](const RawEnd2End &a, const RawEnd2End &b) {
                return a.score > b.score;
              });

    const size_t limit = std::min(kept.size(),
                                  static_cast<size_t>(max_number_boxes));
    detections.reserve(limit);
    for (size_t i = 0; i < limit; ++i) {
      const auto &k = kept[i];
      const cv::Rect2f box_f = scaleBoxFromLetterbox(
          k.x1, k.y1, k.x2, k.y2, info, origin_width, origin_height);
      if (box_f.width > 0.0F && box_f.height > 0.0F) {
        detections.push_back(makeDetectionFromRect(box_f, k.score, k.class_id,
                                                   origin_width, origin_height));
      }
    }
    return;
  }

  // Standard NMS layout: [4+C, N] (channels-first Ultralytics) or [N, 4+C]
  const bool channels_first = (raw.rows < raw.cols && raw.rows >= 5);
  const int num_preds = channels_first ? raw.cols : raw.rows;
  const int num_attrs = channels_first ? raw.rows : raw.cols;
  const int num_classes = num_attrs - 4;
  if (num_classes <= 0 || num_preds <= 0) {
    return;
  }

  thread_local std::vector<cv::Rect2f> scaled_boxes;
  thread_local std::vector<cv::Rect2f> nms_boxes;
  thread_local std::vector<float> scores;
  thread_local std::vector<int> class_ids;
  thread_local std::vector<int> indices;

  scaled_boxes.clear();
  nms_boxes.clear();
  scores.clear();
  class_ids.clear();
  indices.clear();

  const float *base = raw.ptr<float>();
  for (int i = 0; i < num_preds; ++i) {
    float cx = 0.0F;
    float cy = 0.0F;
    float w = 0.0F;
    float h = 0.0F;
    float best_score = -FLT_MAX;
    int best_cls = -1;

    if (channels_first) {
      cx = base[0 * num_preds + i];
      cy = base[1 * num_preds + i];
      w = base[2 * num_preds + i];
      h = base[3 * num_preds + i];
      for (int c = 0; c < num_classes; ++c) {
        const float s = base[(4 + c) * num_preds + i];
        if (s > best_score) {
          best_score = s;
          best_cls = c;
        }
      }
    } else {
      const float *row = raw.ptr<float>(i);
      cx = row[0];
      cy = row[1];
      w = row[2];
      h = row[3];
      for (int c = 0; c < num_classes; ++c) {
        const float s = row[4 + c];
        if (s > best_score) {
          best_score = s;
          best_cls = c;
        }
      }
    }

    if (best_score <= confidence_threshold || best_cls < 0) {
      continue;
    }

    const float x1 = cx - (w * 0.5F);
    const float y1 = cy - (h * 0.5F);
    const float x2 = cx + (w * 0.5F);
    const float y2 = cy + (h * 0.5F);

    const cv::Rect2f box_f = scaleBoxFromLetterbox(x1, y1, x2, y2, info,
                                                   origin_width, origin_height);
    if (box_f.width <= 0.0F || box_f.height <= 0.0F) {
      continue;
    }

    const float class_offset = static_cast<float>(best_cls) * kNmsClassOffset;
    scaled_boxes.push_back(box_f);
    nms_boxes.emplace_back(box_f.x + class_offset, box_f.y + class_offset,
                           box_f.width, box_f.height);
    scores.push_back(best_score);
    class_ids.push_back(best_cls);
  }

  if (scaled_boxes.empty()) {
    return;
  }

  nmsBoxes(nms_boxes, scores, confidence_threshold, iou_threshold, indices);

  const size_t limit =
      std::min(indices.size(), static_cast<size_t>(max_number_boxes));
  detections.reserve(limit);
  for (size_t i = 0; i < limit; ++i) {
    const int idx = indices[i];
    detections.push_back(makeDetectionFromRect(
        scaled_boxes[idx], scores[idx], class_ids[idx], origin_width,
        origin_height));
  }
}

void YOLOModel::predict(const cv::Mat &image,
                        std::vector<detectiondata::Detection> &detections,
                        Timings &timings, float confidence_threshold,
                        float iou_threshold, int max_number_boxes) {
  auto start_total = std::chrono::high_resolution_clock::now();

  if (image.empty()) {
    throw std::invalid_argument("Input image is empty");
  }

  const int origin_height = image.rows;
  const int origin_width = image.cols;

  LetterboxInfo info;
  auto start_pre = std::chrono::high_resolution_clock::now();
  cv::Mat input_tensor;
  preprocess(image, input_tensor, info);
  auto end_pre = std::chrono::high_resolution_clock::now();
  timings.preprocess =
      std::chrono::duration<float, std::milli>(end_pre - start_pre).count();

  auto start_run = std::chrono::high_resolution_clock::now();
  std::vector<cv::Mat> outputs;
  ort_session_->run(input_tensor, outputs);
  auto end_run = std::chrono::high_resolution_clock::now();
  timings.ort_run =
      std::chrono::duration<float, std::milli>(end_run - start_run).count();

  auto start_post = std::chrono::high_resolution_clock::now();
  postProcess(outputs, info, origin_height, origin_width, detections,
              confidence_threshold, iou_threshold, max_number_boxes);
  auto end_post = std::chrono::high_resolution_clock::now();
  timings.postprocess =
      std::chrono::duration<float, std::milli>(end_post - start_post).count();

  auto end_total = std::chrono::high_resolution_clock::now();
  timings.total =
      std::chrono::duration<float, std::milli>(end_total - start_total).count();
}

void YOLOModel::saveDetections(
    const cv::Mat &image,
    const std::vector<detectiondata::Detection> &detections,
    const std::string &save_path) const {
  saveDetections(image, detections, save_path, class_names_);
}

void YOLOModel::saveDetections(
    const cv::Mat &image,
    const std::vector<detectiondata::Detection> &detections,
    const std::string &save_path, const std::vector<std::string> &class_names) {
  cv::Mat result;
  drawDetections(image, detections, result, class_names, -1.0);

  const std::filesystem::path p(save_path);
  if (p.has_parent_path() && !p.parent_path().empty()) {
    std::filesystem::create_directories(p.parent_path());
  }
  if (!cv::imwrite(save_path, result)) {
    throw std::runtime_error("Failed to save annotated image to: " + save_path);
  }
}

} // namespace yolo
