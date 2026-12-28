#include "yolo_model.hpp"
#include <logger.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <exception>
#include <utility>

namespace yolo {

YOLOModel::YOLOModel(PrivateTag /*tag*/, YoloOutputFormat output_format)
    : output_format_(output_format) {}

auto YOLOModel::create(std::string_view model_path, std::string_view device,
                       onnx_rt::Provider provider,
                       std::string_view trt_cache_path,
                       std::string_view labels_path,
                       YoloOutputFormat output_format)
    -> std::expected<std::unique_ptr<YOLOModel>, YoloError> {

  auto model = std::make_unique<YOLOModel>(PrivateTag{}, output_format);
  auto init_res =
      model->init(model_path, device, provider, trt_cache_path, labels_path);

  if (!init_res) {
    return std::unexpected(init_res.error());
  }

  return model;
}

auto YOLOModel::init(std::string_view model_path, std::string_view device,
                     onnx_rt::Provider provider,
                     std::string_view trt_cache_path,
                     std::string_view labels_path)
    -> std::expected<void, YoloError> {

  logger::info(my_name_) << "Initializing YOLO model...";

  auto session_res = onnx_rt::OnnxRuntimeSession::create(
      model_path, device, provider, trt_cache_path);

  if (!session_res) {
    logger::err(my_name_) << "Failed to create ONNX Runtime session: "
                          << onnx_rt::OnnxUtils::errorToString(
                                 session_res.error());
    return std::unexpected(YoloError::ModelInitFailed);
  }

  ort_session_ = std::move(*session_res);

  const auto input_shape = ort_session_->getInputShape();
  if (input_shape.size() != TENSOR_DIMS_4D) {
    logger::err(my_name_) << "Model input must have 4D NCHW shape, got "
                          << onnx_rt::OnnxUtils::shapeToString(input_shape);
    return std::unexpected(YoloError::InvalidModelMetadata);
  }

  input_channels_ = (input_shape[1] > 0) ? static_cast<int>(input_shape[1]) : 3;
  input_height_ = (input_shape[2] > 0) ? static_cast<int>(input_shape[2])
                                       : DEFAULT_INPUT_SIZE;
  input_width_ = (input_shape[3] > 0) ? static_cast<int>(input_shape[3])
                                      : DEFAULT_INPUT_SIZE;

  if (!labels_path.empty()) {
    auto names_res = YoloUtils::loadClassNames(labels_path);
    if (!names_res) {
      return std::unexpected(names_res.error());
    }
    class_names_ = std::move(*names_res);
    logger::info(my_name_) << "Loaded " << class_names_.size()
                           << " class names from " << labels_path;
  }

  logger::info(my_name_) << "Model resolution: " << input_width_ << "x"
                         << input_height_ << " (C=" << input_channels_
                         << ", format="
                         << YoloUtils::outputFormatToString(output_format_)
                         << ")";

  return warmup();
}

auto YOLOModel::warmup() -> std::expected<void, YoloError> {
  const auto res = ort_session_->warmup();
  if (!res) {
    logger::err(my_name_) << "Warmup failed: "
                          << onnx_rt::OnnxUtils::errorToString(res.error());
    return std::unexpected(YoloError::WarmupFailed);
  }
  return {};
}

auto YOLOModel::getActiveProvider() const -> std::string {
  return ort_session_->getActiveProvider();
}

auto YOLOModel::getClassNames() const -> const std::vector<std::string> & {
  return class_names_;
}

auto YOLOModel::makeDetectionFromRect(const cv::Rect2f &box_f, float score,
                                      int class_id, int orig_width,
                                      int orig_height)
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
  det.box =
      detectiondata::BoundingBox(static_cast<int>(std::round(box_f.x)),
                                 static_cast<int>(std::round(box_f.y)),
                                 static_cast<int>(std::round(box_f.width)),
                                 static_cast<int>(std::round(box_f.height)));
  return det;
}

auto YOLOModel::extractBestChannelsFirst(std::span<const float> base,
                                         int pred_idx, int num_preds,
                                         int num_classes, int coord_count)
    -> BestPred {
  const auto stride = static_cast<size_t>(num_preds);
  const auto offset = static_cast<size_t>(pred_idx);
  BestPred pred;
  pred.best_score = -FLT_MAX;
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

auto YOLOModel::extractBestChannelsLast(std::span<const float> row,
                                        int num_classes, int coord_count)
    -> BestPred {
  BestPred pred;
  pred.best_score = -FLT_MAX;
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

auto YOLOModel::preprocess(const cv::Mat &image) const
    -> std::expected<PreprocessResult, YoloError> {
  if (image.empty()) {
    logger::err(my_name_) << "preprocess received empty image";
    return std::unexpected(YoloError::EmptyImage);
  }

  try {
    cv::Mat bgr;
    if (image.channels() == 3) {
      bgr = image;
    } else if (image.channels() == 4) {
      cv::cvtColor(image, bgr, cv::COLOR_BGRA2BGR);
    } else if (image.channels() == 1) {
      cv::cvtColor(image, bgr, cv::COLOR_GRAY2BGR);
    } else {
      logger::err(my_name_)
          << "Unsupported input image channel count: " << image.channels();
      return std::unexpected(YoloError::PreprocessFailed);
    }

    auto letterboxed_res =
        YoloUtils::letterBox(bgr, cv::Size(input_width_, input_height_));
    if (!letterboxed_res) {
      return std::unexpected(letterboxed_res.error());
    }

    PreprocessResult result;
    result.info = letterboxed_res->info;
    const cv::Mat &letterboxed = letterboxed_res->image;

    if (input_channels_ == 1) {
      const std::array<int, TENSOR_DIMS_4D> dims = {
          1,
          1,
          input_height_,
          input_width_,
      };
      result.tensor.create(static_cast<int>(dims.size()), dims.data(), CV_32F);
      cv::Mat gray;
      cv::cvtColor(letterboxed, gray, cv::COLOR_BGR2GRAY);
      cv::Mat plane(input_height_, input_width_, CV_32F,
                    result.tensor.ptr<float>());
      gray.convertTo(plane, CV_32F, PIXEL_SCALE);
      return result;
    }

    cv::dnn::blobFromImage(letterboxed, result.tensor, PIXEL_SCALE, cv::Size(),
                           cv::Scalar(), /*swapRB=*/true, /*crop=*/false,
                           CV_32F);
    return result;
  } catch (const std::exception &exc) {
    logger::err(my_name_) << "Preprocessing failed: " << exc.what();
    return std::unexpected(YoloError::PreprocessFailed);
  }
}

auto YOLOModel::postprocessEnd2End(const cv::Mat &raw,
                                   const LetterboxInfo &info, int origin_height,
                                   int origin_width, float confidence_threshold,
                                   int max_number_boxes)
    -> std::expected<std::vector<detectiondata::Detection>, YoloError> {
  if (raw.cols < END2END_COLS) {
    logger::err("YOLOModel")
        << "END2END YOLO output expects at least 6 columns per detection";
    return std::unexpected(YoloError::InvalidOutputs);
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
      kept.push_back({
          .box_x1 = row[0],
          .box_y1 = row[1],
          .box_x2 = row[2],
          .box_y2 = row[3],
          .score = score,
          .class_id = static_cast<int>(std::round(row[END2END_CLASS_IDX])),
      });
    }
  }

  std::ranges::sort(kept,
                    [](const RawEnd2End &lhs, const RawEnd2End &rhs) -> bool {
                      return lhs.score > rhs.score;
                    });

  std::vector<detectiondata::Detection> detections;
  const size_t limit =
      std::min(kept.size(), static_cast<size_t>(max_number_boxes));
  detections.reserve(limit);
  for (size_t idx = 0; idx < limit; ++idx) {
    const auto &cand = kept[idx];
    const cv::Rect2f box_f = YoloUtils::scaleBoxFromLetterbox(
        cand.box_x1, cand.box_y1, cand.box_x2, cand.box_y2, info, origin_width,
        origin_height);
    if (box_f.width > 0.0F && box_f.height > 0.0F) {
      detections.push_back(makeDetectionFromRect(
          box_f, cand.score, cand.class_id, origin_width, origin_height));
    }
  }
  return detections;
}

auto YOLOModel::postprocessNms(const cv::Mat &raw, const LetterboxInfo &info,
                               int origin_height, int origin_width,
                               float confidence_threshold, float iou_threshold,
                               int max_number_boxes)
    -> std::vector<detectiondata::Detection> {
  std::vector<detectiondata::Detection> detections;
  const bool channels_first =
      (raw.rows < raw.cols && raw.rows >= MIN_NMS_ATTRS);
  const int num_preds = channels_first ? raw.cols : raw.rows;
  const int num_attrs = channels_first ? raw.rows : raw.cols;
  const int num_classes = num_attrs - BOX_COORD_COUNT;
  if (num_classes <= 0 || num_preds <= 0) {
    return detections;
  }

  thread_local std::vector<cv::Rect2f> scaled_boxes;
  thread_local std::vector<cv::Rect2f> nms_boxes;
  thread_local std::vector<float> scores;
  thread_local std::vector<int> class_ids;

  scaled_boxes.clear();
  nms_boxes.clear();
  scores.clear();
  class_ids.clear();

  const size_t total_elems =
      static_cast<size_t>(raw.rows) * static_cast<size_t>(raw.cols);
  const std::span<const float> base(raw.ptr<float>(), total_elems);
  const auto row_cols = static_cast<size_t>(raw.cols);

  if (channels_first) {
    thread_local std::vector<float> best_scores;
    thread_local std::vector<int> best_classes;
    best_scores.assign(static_cast<size_t>(num_preds), confidence_threshold);
    best_classes.assign(static_cast<size_t>(num_preds), -1);

    const auto stride = static_cast<size_t>(num_preds);
    for (int cls = 0; cls < num_classes; ++cls) {
      const auto row_offset =
          (static_cast<size_t>(BOX_COORD_COUNT) + static_cast<size_t>(cls)) *
          stride;
      const float *cls_row = base.data() + row_offset;
      for (int pred_idx = 0; pred_idx < num_preds; ++pred_idx) {
        const float score = cls_row[pred_idx];
        if (score > best_scores[pred_idx]) {
          best_scores[pred_idx] = score;
          best_classes[pred_idx] = cls;
        }
      }
    }

    const float *cx_row = base.data();
    const float *cy_row = base.data() + stride;
    const float *w_row = base.data() + (2U * stride);
    const float *h_row = base.data() + (3U * stride);

    for (int pred_idx = 0; pred_idx < num_preds; ++pred_idx) {
      const int best_cls = best_classes[pred_idx];
      if (best_cls < 0) {
        continue;
      }
      const float box_w = w_row[pred_idx];
      const float box_h = h_row[pred_idx];
      const float box_x1 = cx_row[pred_idx] - (box_w * HALF);
      const float box_y1 = cy_row[pred_idx] - (box_h * HALF);
      const float box_x2 = cx_row[pred_idx] + (box_w * HALF);
      const float box_y2 = cy_row[pred_idx] + (box_h * HALF);

      const cv::Rect2f box_f = YoloUtils::scaleBoxFromLetterbox(
          box_x1, box_y1, box_x2, box_y2, info, origin_width, origin_height);
      if (box_f.width <= 0.0F || box_f.height <= 0.0F) {
        continue;
      }

      const float class_offset = static_cast<float>(best_cls) * NMS_CLASS_OFFSET;
      scaled_boxes.push_back(box_f);
      nms_boxes.emplace_back(box_f.x + class_offset, box_f.y + class_offset,
                             box_f.width, box_f.height);
      scores.push_back(best_scores[pred_idx]);
      class_ids.push_back(best_cls);
    }
  } else {
    for (int pred_idx = 0; pred_idx < num_preds; ++pred_idx) {
      const BestPred pred = extractBestChannelsLast(
          std::span<const float>(raw.ptr<float>(pred_idx), row_cols),
          num_classes, BOX_COORD_COUNT);

      if (pred.best_score <= confidence_threshold || pred.best_cls < 0) {
        continue;
      }

      const float box_x1 = pred.center_x - (pred.box_w * HALF);
      const float box_y1 = pred.center_y - (pred.box_h * HALF);
      const float box_x2 = pred.center_x + (pred.box_w * HALF);
      const float box_y2 = pred.center_y + (pred.box_h * HALF);

      const cv::Rect2f box_f = YoloUtils::scaleBoxFromLetterbox(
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
  }

  if (scaled_boxes.empty()) {
    return detections;
  }

  const std::vector<int> indices = YoloUtils::nmsBoxes(
      nms_boxes, scores, confidence_threshold, iou_threshold);

  const size_t limit =
      std::min(indices.size(), static_cast<size_t>(max_number_boxes));
  detections.reserve(limit);
  for (size_t idx = 0; idx < limit; ++idx) {
    const int kept_idx = indices[idx];
    detections.push_back(makeDetectionFromRect(
        scaled_boxes[kept_idx], scores[kept_idx], class_ids[kept_idx],
        origin_width, origin_height));
  }
  return detections;
}

auto YOLOModel::postProcess(const std::vector<cv::Mat> &outputs,
                            const LetterboxInfo &info, int origin_height,
                            int origin_width, float confidence_threshold,
                            float iou_threshold, int max_number_boxes) const
    -> std::expected<std::vector<detectiondata::Detection>, YoloError> {
  if (max_number_boxes <= 0 || outputs.empty()) {
    return std::vector<detectiondata::Detection>{};
  }

  cv::Mat raw = outputs[0];
  if (raw.dims == 3) {
    raw = raw.reshape(1, {raw.size[1], raw.size[2]});
  } else if (raw.dims != 2) {
    logger::err(my_name_) << "Expected 2D or 3D YOLO output tensor";
    return std::unexpected(YoloError::InvalidOutputs);
  }

  if (raw.rows <= 0 || raw.cols <= 0) {
    return std::vector<detectiondata::Detection>{};
  }

  YoloOutputFormat fmt = output_format_;
  if (fmt == YoloOutputFormat::AUTO) {
    fmt = (raw.cols == END2END_COLS && raw.rows != END2END_COLS)
              ? YoloOutputFormat::END2END
              : YoloOutputFormat::NMS;
  }

  if (fmt == YoloOutputFormat::END2END) {
    return postprocessEnd2End(raw, info, origin_height, origin_width,
                              confidence_threshold, max_number_boxes);
  }
  return postprocessNms(raw, info, origin_height, origin_width,
                        confidence_threshold, iou_threshold, max_number_boxes);
}

auto YOLOModel::predict(const cv::Mat &image, float confidence_threshold,
                        float iou_threshold, int max_number_boxes) const
    -> std::expected<PredictionResult, YoloError> {
  const auto start_total = std::chrono::high_resolution_clock::now();

  if (image.empty()) {
    logger::err(my_name_) << "predict received empty image";
    return std::unexpected(YoloError::EmptyImage);
  }

  PredictionResult result;
  const int origin_height = image.rows;
  const int origin_width = image.cols;

  const auto start_pre = std::chrono::high_resolution_clock::now();
  const auto prep_res = preprocess(image);
  if (!prep_res) {
    return std::unexpected(prep_res.error());
  }
  const auto end_pre = std::chrono::high_resolution_clock::now();
  result.timings.preprocess =
      std::chrono::duration<float, std::milli>(end_pre - start_pre).count();

  const auto start_run = std::chrono::high_resolution_clock::now();
  const auto outputs_res = ort_session_->run(prep_res->tensor);
  if (!outputs_res) {
    logger::err(my_name_) << "ONNX Runtime run failed: "
                          << onnx_rt::OnnxUtils::errorToString(
                                 outputs_res.error());
    return std::unexpected(YoloError::InferenceFailed);
  }
  const auto end_run = std::chrono::high_resolution_clock::now();
  result.timings.ort_run =
      std::chrono::duration<float, std::milli>(end_run - start_run).count();

  const auto start_post = std::chrono::high_resolution_clock::now();
  auto dets_res =
      postProcess(*outputs_res, prep_res->info, origin_height, origin_width,
                  confidence_threshold, iou_threshold, max_number_boxes);
  if (!dets_res) {
    return std::unexpected(dets_res.error());
  }
  result.detections = std::move(*dets_res);
  const auto end_post = std::chrono::high_resolution_clock::now();
  result.timings.postprocess =
      std::chrono::duration<float, std::milli>(end_post - start_post).count();

  const auto end_total = std::chrono::high_resolution_clock::now();
  result.timings.total =
      std::chrono::duration<float, std::milli>(end_total - start_total).count();
  return result;
}

auto YOLOModel::saveDetections(
    const cv::Mat &image,
    const std::vector<detectiondata::Detection> &detections,
    std::string_view save_path) const -> std::expected<void, YoloError> {
  return saveDetections(image, detections, save_path, class_names_);
}

auto YOLOModel::saveDetections(
    const cv::Mat &image,
    const std::vector<detectiondata::Detection> &detections,
    std::string_view save_path, const std::vector<std::string> &class_names)
    -> std::expected<void, YoloError> {
  return YoloUtils::saveDetections(image, detections, save_path, class_names);
}

} // namespace yolo
