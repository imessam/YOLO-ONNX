#include "yolo_model.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>

int main(int argc, char **argv) {
  const std::string model_path =
      (argc > 1) ? argv[1] : "models/onnx/yolo11n.onnx";
  const std::string labels_path = (argc > 2) ? argv[2] : "assets/coco.names";
  const std::string image_path =
      (argc > 3) ? argv[3] : "assets/drone_street.jpg";
  const std::string device = (argc > 4) ? argv[4] : "cpu";
  const std::string output_path =
      (argc > 5) ? argv[5] : "output/demo_yolo_cpp.jpg";

  auto model_res = yolo::YOLOModel::create(
      model_path, device, onnx_rt::Provider::AUTO, "", labels_path);
  if (!model_res) {
    std::cerr << "Error: " << yolo::YoloUtils::errorToString(model_res.error())
              << '\n';
    return 1;
  }
  const auto &model = *(*model_res);

  const cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    std::cerr << "Error: Could not load image: " << image_path << '\n';
    return 1;
  }

  const auto pred_res = model.predict(image);
  if (!pred_res) {
    std::cerr << "Error: " << yolo::YoloUtils::errorToString(pred_res.error())
              << '\n';
    return 1;
  }
  const auto &detections = pred_res->detections;
  const auto &timings = pred_res->timings;

  const float proc_ms =
      timings.preprocess + timings.ort_run + timings.postprocess;
  const auto &names = model.getClassNames();

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "=== YOLO C++ Demo ===\n"
            << "Model:       " << model_path << '\n'
            << "Provider:    " << model.getActiveProvider() << '\n'
            << "Image:       " << image_path << " (" << image.cols << "x"
            << image.rows << ")\n"
            << "Timings:     pre=" << timings.preprocess
            << " ms, ort=" << timings.ort_run
            << " ms, post=" << timings.postprocess << " ms, total=" << proc_ms
            << " ms (" << (proc_ms > 0.0F ? 1000.0F / proc_ms : 0.0F)
            << " FPS)\n"
            << "Detections:  " << detections.size() << '\n';

  const size_t show = std::min<size_t>(detections.size(), 10);
  for (size_t idx = 0; idx < show; ++idx) {
    const auto &det = detections[idx];
    const std::string label =
        (det.class_id >= 0 && static_cast<size_t>(det.class_id) < names.size())
            ? names[static_cast<size_t>(det.class_id)]
            : ("class_" + std::to_string(det.class_id));
    std::cout << "  [" << idx << "] " << label << " (" << det.class_id
              << ") conf=" << det.conf << " box=[" << det.box.x_left << ", "
              << det.box.y_top << ", " << det.box.width << ", "
              << det.box.height << "]\n";
  }

  const auto save_res = model.saveDetections(image, detections, output_path);
  if (!save_res) {
    std::cerr << "Error: " << yolo::YoloUtils::errorToString(save_res.error())
              << '\n';
    return 1;
  }
  std::cout << "Saved annotated output to: " << output_path << '\n';
  return 0;
}
