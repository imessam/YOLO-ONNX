#include "utils.hpp"
#include "yolo_model.hpp"
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>

class YoloVideoCliArgs {
public:
  std::string model_path;
  std::string video_path;
  std::string labels_path;
  std::string output_path = "../output/output.mp4";
  float threshold = yolo::YOLOModel::DEFAULT_CONFIDENCE_THRESHOLD;
  float iou = yolo::YOLOModel::DEFAULT_IOU_THRESHOLD;
  int max_boxes = yolo::YOLOModel::DEFAULT_MAX_NUMBER_BOXES;
  size_t max_frames = 0;
  std::string format = "auto";
  std::string device = "gpu";
  std::string provider = "auto";
  std::string trt_cache_path;
  bool show_help = false;

  static void printUsage(const char *program_name) {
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
      -> std::optional<YoloVideoCliArgs> {
    YoloVideoCliArgs args;
    for (int idx = 1; idx < argc; ++idx) {
      const std::string arg = argv[idx];
      if (arg == "--help" || arg == "-h") {
        args.show_help = true;
        return args;
      }
      if (arg == "--model" && idx + 1 < argc) {
        args.model_path = argv[++idx];
      } else if (arg == "--video" && idx + 1 < argc) {
        args.video_path = argv[++idx];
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
      } else if (arg == "--max_frames" && idx + 1 < argc) {
        args.max_frames = static_cast<size_t>(std::stoull(argv[++idx]));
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
    if (args.video_path.empty()) {
      std::cerr << "Error: --video is required\n";
      return std::nullopt;
    }
    return args;
  }
};

int main(int argc, char **argv) {
  const auto args_opt = YoloVideoCliArgs::parse(argc, argv);
  if (!args_opt || args_opt->show_help) {
    YoloVideoCliArgs::printUsage(argv[0]);
    return (args_opt && args_opt->show_help) ? 0 : 1;
  }
  const YoloVideoCliArgs &args = *args_opt;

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

  auto model_res = yolo::YOLOModel::create(args.model_path, args.device,
                                           *provider_res, args.trt_cache_path,
                                           args.labels_path, *format_res);
  if (!model_res) {
    std::cerr << "Error: " << yolo::YoloUtils::errorToString(model_res.error())
              << '\n';
    return 1;
  }
  const auto &model = *(*model_res);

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
    const auto pred_res =
        model.predict(frame, args.threshold, args.iou, args.max_boxes);
    if (!pred_res) {
      std::cerr << "Error: " << yolo::YoloUtils::errorToString(pred_res.error())
                << '\n';
      return 1;
    }
    const double current_fps = pred_res->timings.total > 0.0F
                                   ? (1000.0 / pred_res->timings.total)
                                   : 0.0;
    const auto annotated_res = yolo::YoloUtils::drawDetections(
        frame, pred_res->detections, model.getClassNames(), current_fps);
    if (!annotated_res) {
      std::cerr << "Error: "
                << yolo::YoloUtils::errorToString(annotated_res.error())
                << '\n';
      return 1;
    }
    writer.write(*annotated_res);

    ++frame_count;
    if (args.max_frames > 0 && frame_count >= args.max_frames) {
      break;
    }
  }

  std::cout << "Done! Saved " << frame_count
            << " frames to: " << args.output_path << '\n';
  return 0;
}
