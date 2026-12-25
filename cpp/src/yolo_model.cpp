#include "yolo_model.hpp"
#include "cv_core/logger.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <span>
#include <stdexcept>

namespace yolo {

namespace {

auto toLowerAscii(std::string_view text) -> std::string {
  std::string out(text);
  std::ranges::transform(out, out.begin(), [](unsigned char chr) -> char {
    return static_cast<char>(std::tolower(chr));
  });
  return out;
}

auto makeDetectionFromRect(const cv::Rect2f &box_f, float score, int class_id,
                           int orig_width, int orig_height)
    -> detectiondata::Detection {
  detectiondata::Detection det;
  det.conf = score;
  det.class_id = class_id;

  const float inv_w =
      orig_width > 0 ? (1.0F / static_cast<float>(orig_width)) : 0.0F;
  const float inv_h =
      orig_height > 0 ? (1.0F / static_cast<float>(orig_height)) : 0.0F;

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

struct BestPred {
  float center_x{0.0F};
  float center_y{0.0F};
  float box_w{0.0F};
  float box_h{0.0F};
  float best_score{-FLT_MAX};
  int best_cls{-1};
};

auto extractBestChannelsFirst(std::span<const float> base, int pred_idx,
                              int num_preds, int num_classes, int coord_count)
    -> BestPred {
  const auto stride = static_cast<size_t>(num_preds);
  const auto offset = static_cast<size_t>(pred_idx);
  BestPred pred;
  pred.center_x = base[offset];
  pred.center_y = base[stride + offset];
  pred.box_w = base[(2U * stride) + offset];
  pred.box_h = base[(3U * stride) + offset];
  for (int cls = 0; cls < num_classes; ++cls) {
    const auto row_idx =
        static_cast<size_t>(coord_count) + static_cast<size_t>(cls);
    const float score = base[(row_idx * stride) + offset];
    if (score > pred.best_score) {
      pred.best_score = score;
      pred.best_cls = cls;
    }
  }
  return pred;
}

auto extractBestChannelsLast(std::span<const float> row, int num_classes,
                             int coord_count) -> BestPred {
  BestPred pred;
  pred.center_x = row[0];
  pred.center_y = row[1];
  pred.box_w = row[2];
  pred.box_h = row[3];
  for (int cls = 0; cls < num_classes; ++cls) {
    const float score =
        row[static_cast<size_t>(coord_count) + static_cast<size_t>(cls)];
    if (score > pred.best_score) {
      pred.best_score = score;
      pred.best_cls = cls;
    }
  }
  return pred;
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

  const auto plane_size =
      static_cast<size_t>(input_height_) * static_cast<size_t>(input_width_);
  std::array<int, TENSOR_DIMS_4D> dims = {1, input_channels_, input_height_,
                                          input_width_};
  output.create(static_cast<int>(dims.size()), dims.data(), CV_32F);
  auto *out_ptr = output.ptr<float>();

  if (input_channels_ == 1) {
    cv::Mat gray;
    cv::cvtColor(letterboxed, gray, cv::COLOR_RGB2GRAY);
    cv::Mat plane(input_height_, input_width_, CV_32F, out_ptr);
    gray.convertTo(plane, CV_32F, PIXEL_SCALE);
    return;
  }

  // Single-pass HWC uint8 RGB -> CHW float32 [0, 1] directly into `output`
  const std::span<float> tensor_span(out_ptr, RGB_CHANNELS * plane_size);
  const auto r_dst = tensor_span.subspan(0U, plane_size);
  const auto g_dst = tensor_span.subspan(plane_size, plane_size);
  const auto b_dst = tensor_span.subspan(2U * plane_size, plane_size);
  const auto width_sz = static_cast<size_t>(input_width_);

  for (int row = 0; row < input_height_; ++row) {
    const std::span<const uint8_t> src_row(letterboxed.ptr<uint8_t>(row),
                                           width_sz * RGB_CHANNELS);
    const size_t row_offset = static_cast<size_t>(row) * width_sz;
    for (int col = 0; col < input_width_; ++col) {
      const size_t dst_idx = row_offset + static_cast<size_t>(col);
      const size_t src_idx = RGB_CHANNELS * static_cast<size_t>(col);
      r_dst[dst_idx] = static_cast<float>(src_row[src_idx]) * PIXEL_SCALE;
      g_dst[dst_idx] = static_cast<float>(src_row[src_idx + 1U]) * PIXEL_SCALE;
      b_dst[dst_idx] = static_cast<float>(src_row[src_idx + 2U]) * PIXEL_SCALE;
    }
  }
}

void YOLOModel::postprocessEnd2End(
    const cv::Mat &raw, const LetterboxInfo &info, int origin_height,
    int origin_width, std::vector<detectiondata::Detection> &detections,
    float confidence_threshold, int max_number_boxes) {
  if (raw.cols < END2END_COLS) {
    throw std::runtime_error(
        "END2END YOLO output expects at least 6 columns per detection");
  }

  struct RawEnd2End {
    float box_x1;
    float box_y1;
    float box_x2;
    float box_y2;
    float score;
    int class_id;
  };
  const auto row_cols = static_cast<size_t>(raw.cols);
  std::vector<RawEnd2End> kept;
  kept.reserve(static_cast<size_t>(raw.rows));

  for (int row_idx = 0; row_idx < raw.rows; ++row_idx) {
    const std::span<const float> row(raw.ptr<float>(row_idx), row_cols);
    const float score = row[END2END_SCORE_IDX];
    if (score > confidence_threshold) {
      kept.push_back({row[0], row[1], row[2], row[3], score,
                      static_cast<int>(std::round(row[END2END_CLASS_IDX]))});
    }
  }

  std::ranges::sort(kept,
                    [](const RawEnd2End &lhs, const RawEnd2End &rhs) -> bool {
                      return lhs.score > rhs.score;
                    });

  const size_t limit =
      std::min(kept.size(), static_cast<size_t>(max_number_boxes));
  detections.reserve(limit);
  for (size_t idx = 0; idx < limit; ++idx) {
    const auto &cand = kept[idx];
    const cv::Rect2f box_f =
        scaleBoxFromLetterbox(cand.box_x1, cand.box_y1, cand.box_x2,
                              cand.box_y2, info, origin_width, origin_height);
    if (box_f.width > 0.0F && box_f.height > 0.0F) {
      detections.push_back(makeDetectionFromRect(box_f, cand.score,
                                                 cand.class_id, origin_width,
                                                 origin_height));
    }
  }
}

void YOLOModel::postprocessNms(
    const cv::Mat &raw, const LetterboxInfo &info, int origin_height,
    int origin_width, std::vector<detectiondata::Detection> &detections,
    float confidence_threshold, float iou_threshold,
    int max_number_boxes) {
  // Standard NMS layout: [4+C, N] (channels-first Ultralytics) or [N, 4+C]
  const bool channels_first = (raw.rows < raw.cols && raw.rows >= MIN_NMS_ATTRS);
  const int num_preds = channels_first ? raw.cols : raw.rows;
  const int num_attrs = channels_first ? raw.rows : raw.cols;
  const int num_classes = num_attrs - BOX_COORD_COUNT;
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

  const size_t total_elems =
      static_cast<size_t>(raw.rows) * static_cast<size_t>(raw.cols);
  const std::span<const float> base(raw.ptr<float>(), total_elems);
  const auto row_cols = static_cast<size_t>(raw.cols);

  for (int pred_idx = 0; pred_idx < num_preds; ++pred_idx) {
    const BestPred pred =
        channels_first
            ? extractBestChannelsFirst(base, pred_idx, num_preds, num_classes,
                                       BOX_COORD_COUNT)
            : extractBestChannelsLast(
                  std::span<const float>(raw.ptr<float>(pred_idx), row_cols),
                  num_classes, BOX_COORD_COUNT);

    if (pred.best_score <= confidence_threshold || pred.best_cls < 0) {
      continue;
    }

    const float box_x1 = pred.center_x - (pred.box_w * HALF);
    const float box_y1 = pred.center_y - (pred.box_h * HALF);
    const float box_x2 = pred.center_x + (pred.box_w * HALF);
    const float box_y2 = pred.center_y + (pred.box_h * HALF);

    const cv::Rect2f box_f = scaleBoxFromLetterbox(
        box_x1, box_y1, box_x2, box_y2, info, origin_width, origin_height);
    if (box_f.width <= 0.0F || box_f.height <= 0.0F) {
      continue;
    }

    const float class_offset =
        static_cast<float>(pred.best_cls) * NMS_CLASS_OFFSET;
    scaled_boxes.push_back(box_f);
    nms_boxes.emplace_back(box_f.x + class_offset, box_f.y + class_offset,
                           box_f.width, box_f.height);
    scores.push_back(pred.best_score);
    class_ids.push_back(pred.best_cls);
  }

  if (scaled_boxes.empty()) {
    return;
  }

  nmsBoxes(nms_boxes, scores, confidence_threshold, iou_threshold, indices);

  const size_t limit =
      std::min(indices.size(), static_cast<size_t>(max_number_boxes));
  detections.reserve(limit);
  for (size_t idx = 0; idx < limit; ++idx) {
    const int kept_idx = indices[idx];
    detections.push_back(makeDetectionFromRect(
        scaled_boxes[kept_idx], scores[kept_idx], class_ids[kept_idx],
        origin_width, origin_height));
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

  YoloOutputFormat fmt = output_format_;
  if (fmt == YoloOutputFormat::AUTO) {
    if (raw.cols == END2END_COLS && raw.rows != END2END_COLS) {
      fmt = YoloOutputFormat::END2END;
    } else {
      fmt = YoloOutputFormat::NMS;
    }
  }

  if (fmt == YoloOutputFormat::END2END) {
    postprocessEnd2End(raw, info, origin_height, origin_width, detections,
                       confidence_threshold, max_number_boxes);
  } else {
    postprocessNms(raw, info, origin_height, origin_width, detections,
                   confidence_threshold, iou_threshold, max_number_boxes);
  }
}

void YOLOModel::predict(const cv::Mat &image,
                        std::vector<detectiondata::Detection> &detections,
                        Timings &timings, float confidence_threshold,
                        float iou_threshold, int max_number_boxes) const {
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

  const std::filesystem::path out_path(save_path);
  if (out_path.has_parent_path() && !out_path.parent_path().empty()) {
    std::filesystem::create_directories(out_path.parent_path());
  }
  if (!cv::imwrite(save_path, result)) {
    throw std::runtime_error("Failed to save annotated image to: " + save_path);
  }
}

} // namespace yolo
