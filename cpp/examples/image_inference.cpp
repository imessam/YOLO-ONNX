#include "yolo_model.hpp"
#include <iomanip>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <optional>
#include <string>

class YoloImageCliArgs {
public:
  std::string model_path;
  std::string image_path;
  std::string labels_path;
  std::string output_path = "../output/output.jpg";
  float threshold = yolo::YOLOModel::DEFAULT_CONFIDENCE_THRESHOLD;
  float iou = yolo::YOLOModel::DEFAULT_IOU_THRESHOLD;
  int max_boxes = yolo::YOLOModel::DEFAULT_MAX_NUMBER_BOXES;
  std::string format = "auto";
  std::string device = "gpu";
  std::string provider = "auto";
  std::string trt_cache_path;
  bool show_help = false;

  static void printUsage(const char *program_name) {
    std::cout
        << "Usage: " << program_name << " [OPTIONS]\n"
        << "Run image inference with a YOLO ONNX model.\n\n"
        << "Required arguments:\n"
        << "  --model PATH        Path to the ONNX model file\n"
        << "  --image PATH        Path to the input image\n\n"
        << "Optional arguments:\n"
        << "  --labels PATH       Path to class names file (e.g. "
           "assets/coco.names)\n"
        << "  --output PATH       Path to save output image (default: "
           "../output/output.jpg)\n"
        << "  --threshold FLOAT   Confidence threshold (default: 0.25)\n"
        << "  --iou FLOAT         IoU threshold for NMS (default: 0.45)\n"
        << "  --max_boxes INT     Maximum number of boxes (default: 300)\n"
        << "  --format STRING     Output format: auto|nms|end2end (default: "
           "auto)\n"
        << "  --device STRING     Device to use: 'gpu' or 'cpu' (default: "
           "gpu)\n"
        << "  --provider STRING   Provider filter: auto|tensorrt|cuda|cpu "
           "(default: auto)\n"
        << "  --trt-cache PATH    Optional TensorRT engine cache directory\n"
        << "  --help              Show this help message\n";
  }

  [[nodiscard]] static auto parse(int argc, char **argv)
      -> std::optional<YoloImageCliArgs> {
    YoloImageCliArgs args;
    for (int idx = 1; idx < argc; ++idx) {
      const std::string arg = argv[idx];
      if (arg == "--help" || arg == "-h") {
        args.show_help = true;
        return args;
      }
      if (arg == "--model" && idx + 1 < argc) {
        args.model_path = argv[++idx];
      } else if (arg == "--image" && idx + 1 < argc) {
        args.image_path = argv[++idx];
      } else if (arg == "--labels" && idx + 1 < argc) {
        args.labels_path = argv[++idx];
      } else if (arg == "--output" && idx + 1 < argc) {
        args.output_path = argv[++idx];
      } else if (arg == "--threshold" && idx + 1 < argc) {
        args.threshold = std::stof(argv[++idx]);
      } else if (arg == "--iou" && idx + 1 < argc) {
        args.iou = std::stof(argv[++idx]);
      } else if (arg == "--max_boxes" && idx + 1 < argc) {
        args.max_boxes = std::stoi(argv[++idx]);
      } else if (arg == "--format" && idx + 1 < argc) {
        args.format = argv[++idx];
      } else if (arg == "--device" && idx + 1 < argc) {
        args.device = argv[++idx];
      } else if (arg == "--provider" && idx + 1 < argc) {
        args.provider = argv[++idx];
      } else if (arg == "--trt-cache" && idx + 1 < argc) {
        args.trt_cache_path = argv[++idx];
      } else {
        std::cerr << "Unknown argument: " << arg << '\n';
        return std::nullopt;
      }
    }

    if (args.model_path.empty()) {
      std::cerr << "Error: --model is required\n";
      return std::nullopt;
    }
    if (args.image_path.empty()) {
      std::cerr << "Error: --image is required\n";
      return std::nullopt;
    }
    return args;
  }
};

int main(int argc, char **argv) {
  const auto args_opt = YoloImageCliArgs::parse(argc, argv);
  if (!args_opt || args_opt->show_help) {
    YoloImageCliArgs::printUsage(argv[0]);
    return (args_opt && args_opt->show_help) ? 0 : 1;
  }
  const YoloImageCliArgs &args = *args_opt;

  const auto provider_res =
      onnx_rt::OnnxUtils::providerFromString(args.provider);
  if (!provider_res) {
    std::cerr << "Error: "
              << onnx_rt::OnnxUtils::errorToString(provider_res.error())
              << '\n';
    return 1;
  }
  const auto format_res = yolo::YoloUtils::outputFormatFromString(args.format);
  if (!format_res) {
    std::cerr << "Error: " << yolo::YoloUtils::errorToString(format_res.error())
              << '\n';
    return 1;
  }

  std::cout << "Initializing YOLO model...\n";
  auto model_res = yolo::YOLOModel::create(args.model_path, args.device,
                                           *provider_res, args.trt_cache_path,
                                           args.labels_path, *format_res);
  if (!model_res) {
    std::cerr << "Error: " << yolo::YoloUtils::errorToString(model_res.error())
              << '\n';
    return 1;
  }
  const auto &model = *(*model_res);

  const cv::Mat image = cv::imread(args.image_path);
  if (image.empty()) {
    std::cerr << "Error: Could not load image: " << args.image_path << '\n';
    return 1;
  }

  const auto pred_res =
      model.predict(image, args.threshold, args.iou, args.max_boxes);
  if (!pred_res) {
    std::cerr << "Error: " << yolo::YoloUtils::errorToString(pred_res.error())
              << '\n';
    return 1;
  }
  const auto &detections = pred_res->detections;
  const auto &timings = pred_res->timings;

  const float processing_time =
      timings.preprocess + timings.ort_run + timings.postprocess;
  const float processing_fps =
      processing_time > 0.0F ? (1000.0F / processing_time) : 0.0F;
  const float total_fps =
      timings.total > 0.0F ? (1000.0F / timings.total) : 0.0F;

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "\n--- Inference Results ---\n";
  std::cout << "Preprocessing:  " << timings.preprocess << " ms\n";
  std::cout << "ORT Run:        " << timings.ort_run << " ms\n";
  std::cout << "Postprocessing: " << timings.postprocess << " ms\n";
  std::cout << "---------------------------------\n";
  std::cout << "Processing (Pre+ORT+Post): " << processing_time << " ms\n";
  std::cout << "Processing FPS:           " << processing_fps << "\n";
  std::cout << "---------------------------------\n";
  std::cout << "Total Latency (inc. I/O):  " << timings.total << " ms\n";
  std::cout << "Total FPS:                " << total_fps << "\n";
  std::cout << "---------------------------------\n";
  std::cout << "Detections found: " << detections.size() << "\n";

  std::cout << "Saving detections to: " << args.output_path << '\n';
  const auto save_res =
      model.saveDetections(image, detections, args.output_path);
  if (!save_res) {
    std::cerr << "Error: " << yolo::YoloUtils::errorToString(save_res.error())
              << '\n';
    return 1;
  }
  std::cout << "Done!\n";
  return 0;
}
