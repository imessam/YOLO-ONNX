#include "yolo_model.hpp"
#include <iomanip>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>

void print_usage(const char *program_name) {
  std::cout
      << "Usage: " << program_name << " [OPTIONS]\n"
      << "Run image inference with a YOLO ONNX model.\n\n"
      << "Required arguments:\n"
      << "  --model PATH        Path to the ONNX model file\n"
      << "  --image PATH        Path to the input image\n\n"
      << "Optional arguments:\n"
      << "  --labels PATH       Path to class names file (e.g. assets/coco.names)\n"
      << "  --output PATH       Path to save output image (default: "
         "../output/output.jpg)\n"
      << "  --threshold FLOAT   Confidence threshold (default: 0.25)\n"
      << "  --iou FLOAT         IoU threshold for NMS (default: 0.45)\n"
      << "  --max_boxes INT     Maximum number of boxes (default: 300)\n"
      << "  --format STRING     Output format: auto|nms|end2end (default: auto)\n"
      << "  --device STRING     Device to use: 'gpu' or 'cpu' (default: gpu)\n"
      << "  --provider STRING   Provider filter: auto|tensorrt|cuda|cpu "
         "(default: auto)\n"
      << "  --trt-cache PATH    Optional TensorRT engine cache directory\n"
      << "  --help              Show this help message\n";
}

struct Args {
  std::string model_path;
  std::string image_path;
  std::string labels_path;
  std::string output_path = "../output/output.jpg";
  float threshold = yolo::DEFAULT_CONFIDENCE_THRESHOLD;
  float iou = yolo::DEFAULT_IOU_THRESHOLD;
  int max_boxes = yolo::DEFAULT_MAX_NUMBER_BOXES;
  std::string format = "auto";
  std::string device = "gpu";
  std::string provider = "auto";
  std::string trt_cache_path;
  bool show_help = false;
};

bool parse_args(int argc, char **argv, Args &args) {
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      args.show_help = true;
      return false;
    } else if (arg == "--model" && i + 1 < argc) {
      args.model_path = argv[++i];
    } else if (arg == "--image" && i + 1 < argc) {
      args.image_path = argv[++i];
    } else if (arg == "--labels" && i + 1 < argc) {
      args.labels_path = argv[++i];
    } else if (arg == "--output" && i + 1 < argc) {
      args.output_path = argv[++i];
    } else if (arg == "--threshold" && i + 1 < argc) {
      args.threshold = std::stof(argv[++i]);
    } else if (arg == "--iou" && i + 1 < argc) {
      args.iou = std::stof(argv[++i]);
    } else if (arg == "--max_boxes" && i + 1 < argc) {
      args.max_boxes = std::stoi(argv[++i]);
    } else if (arg == "--format" && i + 1 < argc) {
      args.format = argv[++i];
    } else if (arg == "--device" && i + 1 < argc) {
      args.device = argv[++i];
    } else if (arg == "--provider" && i + 1 < argc) {
      args.provider = argv[++i];
    } else if (arg == "--trt-cache" && i + 1 < argc) {
      args.trt_cache_path = argv[++i];
    } else {
      std::cerr << "Unknown argument: " << arg << '\n';
      return false;
    }
  }

  if (args.model_path.empty()) {
    std::cerr << "Error: --model is required\n";
    return false;
  }
  if (args.image_path.empty()) {
    std::cerr << "Error: --image is required\n";
    return false;
  }
  return true;
}

int main(int argc, char **argv) {
  Args args;
  try {
    if (!parse_args(argc, argv, args)) {
      print_usage(argv[0]);
      return args.show_help ? 0 : 1;
    }

    std::cout << "Initializing YOLO model...\n";
    yolo::YOLOModel model(args.model_path, args.device,
                          yolo::providerFromString(args.provider),
                          args.trt_cache_path, args.labels_path,
                          yolo::outputFormatFromString(args.format));

    cv::Mat image = cv::imread(args.image_path);
    if (image.empty()) {
      std::cerr << "Error: Could not load image: " << args.image_path << '\n';
      return 1;
    }

    std::vector<detectiondata::Detection> detections;
    yolo::Timings timings;
    model.predict(image, detections, timings, args.threshold, args.iou,
                  args.max_boxes);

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
    model.saveDetections(image, detections, args.output_path);
    std::cout << "Done!\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
  }
}
