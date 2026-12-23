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
  const std::string image_path = (argc > 3) ? argv[3] : "assets/drone_street.jpg";
  const std::string device = (argc > 4) ? argv[4] : "cpu";
  const std::string output_path =
      (argc > 5) ? argv[5] : "output/demo_yolo_cpp.jpg";

  try {
    yolo::YOLOModel model(model_path, device, yolo::Provider::AUTO, "",
                          labels_path);

    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
      std::cerr << "Error: Could not load image: " << image_path << '\n';
      return 1;
    }

    std::vector<detectiondata::Detection> detections;
    yolo::Timings timings;
    model.predict(image, detections, timings);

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
    for (size_t i = 0; i < show; ++i) {
      const auto &d = detections[i];
      const std::string label =
          (d.class_id >= 0 && static_cast<size_t>(d.class_id) < names.size())
              ? names[static_cast<size_t>(d.class_id)]
              : ("class_" + std::to_string(d.class_id));
      std::cout << "  [" << i << "] " << label << " (" << d.class_id
                << ") conf=" << d.conf << " box=[" << d.box.x_left << ", "
                << d.box.y_top << ", " << d.box.width << ", " << d.box.height
                << "]\n";
    }

    model.saveDetections(image, detections, output_path);
    std::cout << "Saved annotated output to: " << output_path << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
  }
}
