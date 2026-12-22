#include "yolo_model.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

auto jsonEscape(const std::string &s) -> std::string {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '\\') {
      out += "\\\\";
    } else if (c == '"') {
      out += "\\\"";
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else {
      out += c;
    }
  }
  return out;
}

struct Stats {
  float mean;
  float median;
  float std;
  float min;
  float max;
};

auto calculateStats(std::vector<float> times) -> Stats {
  if (times.empty()) {
    return {0, 0, 0, 0, 0};
  }
  double sum = 0.0;
  for (float t : times) {
    sum += static_cast<double>(t);
  }
  const double mean = sum / static_cast<double>(times.size());
  double var_sum = 0.0;
  for (float t : times) {
    const double diff = static_cast<double>(t) - mean;
    var_sum += diff * diff;
  }
  const float std_val =
      static_cast<float>(std::sqrt(std::max(0.0, var_sum / times.size())));
  auto [min_it, max_it] = std::minmax_element(times.begin(), times.end());
  std::sort(times.begin(), times.end());
  const size_t n = times.size();
  const float median =
      (n % 2 == 0) ? (times[n / 2 - 1] + times[n / 2]) / 2.0F : times[n / 2];
  return {static_cast<float>(mean), median, std_val, *min_it, *max_it};
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 4) {
    std::cerr << "Usage: " << argv[0]
              << " <model_path> <input_path> <device> [iterations] "
                 "[sleep_sec] [verbose]\n";
    return 1;
  }

  const std::string model_path = argv[1];
  const std::string input_path = argv[2];
  const std::string device = argv[3];
  const int num_iterations = (argc > 4) ? std::stoi(argv[4]) : 100;
  const float sleep_per_image = (argc > 5) ? std::stof(argv[5]) : 0.0F;
  const bool verbose = (argc > 6 && std::string(argv[6]) == "verbose");
  const int warmup_iterations = 10;

  yolo::YOLOModel model(model_path, device);
  std::vector<cv::Mat> images;

  if (fs::is_directory(input_path)) {
    std::vector<fs::path> paths;
    for (const auto &entry : fs::directory_iterator(input_path)) {
      std::string ext = entry.path().extension().string();
      std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
      if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
        paths.push_back(entry.path());
      }
    }
    std::sort(paths.begin(), paths.end());
    for (const auto &p : paths) {
      cv::Mat img = cv::imread(p.string());
      if (!img.empty()) {
        images.push_back(img);
      }
    }
  } else {
    cv::Mat img = cv::imread(input_path);
    if (!img.empty()) {
      images.push_back(img);
    }
  }

  if (images.empty()) {
    std::cerr << "Error: No valid images found at " << input_path << '\n';
    return 1;
  }

  for (int i = 0; i < warmup_iterations; ++i) {
    std::vector<detectiondata::Detection> dets;
    yolo::Timings timings;
    model.predict(images[i % images.size()], dets, timings);
  }

  std::vector<float> pre_times, ort_times, post_times, total_times;
  for (int i = 0; i < num_iterations; ++i) {
    if (sleep_per_image > 0.0F) {
      std::this_thread::sleep_for(
          std::chrono::milliseconds(static_cast<int>(sleep_per_image * 1000)));
    }
    std::vector<detectiondata::Detection> dets;
    yolo::Timings timings;
    model.predict(images[i % images.size()], dets, timings);

    const float total = timings.preprocess + timings.ort_run + timings.postprocess;
    pre_times.push_back(timings.preprocess);
    ort_times.push_back(timings.ort_run);
    post_times.push_back(timings.postprocess);
    total_times.push_back(total);
    if (verbose) {
      std::printf(
          "Iteration %3d: Pre: %6.2fms, ORT: %6.2fms, Post: %6.2fms, Total: "
          "%6.2fms\n",
          i + 1, timings.preprocess, timings.ort_run, timings.postprocess,
          total);
    }
  }

  const auto pre_s = calculateStats(pre_times);
  const auto ort_s = calculateStats(ort_times);
  const auto post_s = calculateStats(post_times);
  const auto tot_s = calculateStats(total_times);
  const double fps = tot_s.median > 0.0F ? (1000.0 / tot_s.median) : 0.0;

  const std::string output_filename = "benchmark_cpp_" + device + ".json";
  std::ofstream ofs(output_filename);
  ofs << "{\n"
      << "  \"implementation\": \"C++\",\n"
      << "  \"device\": \"" << jsonEscape(device) << "\",\n"
      << "  \"num_iterations\": " << num_iterations << ",\n"
      << "  \"data_source\": \"" << jsonEscape(input_path) << "\",\n"
      << "  \"metrics\": {\n"
      << "    \"preprocessing\": {\"mean\": " << pre_s.mean << ", \"median\": " << pre_s.median << ", \"std\": " << pre_s.std << ", \"min\": " << pre_s.min << ", \"max\": " << pre_s.max << "},\n"
      << "    \"ort_run\": {\"mean\": " << ort_s.mean << ", \"median\": " << ort_s.median << ", \"std\": " << ort_s.std << ", \"min\": " << ort_s.min << ", \"max\": " << ort_s.max << "},\n"
      << "    \"postprocessing\": {\"mean\": " << post_s.mean << ", \"median\": " << post_s.median << ", \"std\": " << post_s.std << ", \"min\": " << post_s.min << ", \"max\": " << post_s.max << "},\n"
      << "    \"total_processing\": {\"mean\": " << tot_s.mean << ", \"median\": " << tot_s.median << ", \"std\": " << tot_s.std << ", \"min\": " << tot_s.min << ", \"max\": " << tot_s.max << ", \"fps\": " << fps << "}\n"
      << "  }\n"
      << "}\n";

  std::cout << "Results saved to " << output_filename << '\n';
  return 0;
}
