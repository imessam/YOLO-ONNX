#include "utils.hpp"
#include "yolo_model.hpp"
#include <filesystem>
#include <iostream>
#include <string>

void print_usage(const char *program_name) {
  std::cout
      << "Usage: " << program_name << " [OPTIONS]\n"
      << "Run video inference with a YOLO ONNX model.\n\n"
      << "Required arguments:\n"
      << "  --model PATH        Path to the ONNX model file\n"
      << "  --video PATH        Path to the input video\n\n"
      << "Optional arguments:\n"
      << "  --labels PATH       Path to class names file\n"
      << "  --output PATH       Path to save output video (default: "
         "../output/output.mp4)\n"
      << "  --threshold FLOAT   Confidence threshold (default: 0.25)\n"
      << "  --iou FLOAT         IoU threshold for NMS (default: 0.45)\n"
      << "  --max_boxes INT     Maximum number of boxes (default: 300)\n"
      << "  --max_frames INT    Optional max frames to process (0 = all)\n"
      << "  --format STRING     Output format: auto|nms|end2end (default: auto)\n"
      << "  --device STRING     Device to use: 'gpu' or 'cpu' (default: gpu)\n"
      << "  --provider STRING   Provider filter: auto|tensorrt|cuda|cpu "
         "(default: auto)\n"
      << "  --trt-cache PATH    Optional TensorRT engine cache directory\n"
      << "  --help              Show this help message\n";
}

struct Args {
  std::string model_path;
  std::string video_path;
  std::string labels_path;
  std::string output_path = "../output/output.mp4";
  float threshold = yolo::DEFAULT_CONFIDENCE_THRESHOLD;
  float iou = yolo::DEFAULT_IOU_THRESHOLD;
  int max_boxes = yolo::DEFAULT_MAX_NUMBER_BOXES;
  size_t max_frames = 0;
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
    } else if (arg == "--video" && i + 1 < argc) {
      args.video_path = argv[++i];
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
    } else if (arg == "--max_frames" && i + 1 < argc) {
      args.max_frames = static_cast<size_t>(std::stoull(argv[++i]));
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
  if (args.video_path.empty()) {
    std::cerr << "Error: --video is required\n";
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

    yolo::YOLOModel model(args.model_path, args.device,
                          yolo::providerFromString(args.provider),
                          args.trt_cache_path, args.labels_path,
                          yolo::outputFormatFromString(args.format));

    cv::VideoCapture cap(args.video_path);
    if (!cap.isOpened()) {
      std::cerr << "Error: Could not open video: " << args.video_path << '\n';
      return 1;
    }

    const int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0.0) {
      fps = 30.0;
    }

    const std::filesystem::path out_p(args.output_path);
    if (out_p.has_parent_path() && !out_p.parent_path().empty()) {
      std::filesystem::create_directories(out_p.parent_path());
    }

    int fourcc = cv::VideoWriter::fourcc('a', 'v', 'c', '1');
    cv::VideoWriter writer(args.output_path, fourcc, fps,
                           cv::Size(width, height));
    if (!writer.isOpened()) {
      fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
      writer.open(args.output_path, fourcc, fps, cv::Size(width, height));
    }
    if (!writer.isOpened()) {
      std::cerr << "Error: Could not open output video: " << args.output_path
                << '\n';
      return 1;
    }

    cv::Mat frame;
    size_t frame_count = 0;
    while (cap.read(frame)) {
      std::vector<detectiondata::Detection> detections;
      yolo::Timings timings;
      model.predict(frame, detections, timings, args.threshold, args.iou,
                    args.max_boxes);

      cv::Mat annotated;
      const double current_fps =
          timings.total > 0.0F ? (1000.0 / timings.total) : 0.0;
      yolo::drawDetections(frame, detections, annotated, model.getClassNames(),
                           current_fps);
      writer.write(annotated);

      ++frame_count;
      if (args.max_frames > 0 && frame_count >= args.max_frames) {
        break;
      }
    }

    std::cout << "Done! Saved " << frame_count << " frames to: "
              << args.output_path << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
  }
}
