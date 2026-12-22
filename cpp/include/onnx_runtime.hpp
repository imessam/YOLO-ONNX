#pragma once

#include <cstdint>
#include <memory>
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace yolo {

/**
 * @brief Preferred ONNX Runtime execution provider filter.
 */
enum class Provider : std::uint8_t { AUTO, TensorRT, CUDA, CPU };

[[nodiscard]] auto providerFromString(std::string_view provider) -> Provider;
[[nodiscard]] auto providerToString(Provider provider) -> std::string_view;

[[nodiscard]] auto tensor_type_to_string(ONNXTensorElementDataType type)
    -> const char *;
[[nodiscard]] auto shape_to_string(const std::vector<int64_t> &shape)
    -> std::string;

/**
 * @brief Wrapper class for managing an ONNX Runtime inference session.
 */
class OnnxRuntimeSession {
public:
  explicit OnnxRuntimeSession(std::string_view model_path,
                              std::string_view device = "gpu",
                              Provider try_provider = Provider::AUTO,
                              std::string_view trt_cache_path = "");

  void warmup();
  void run(const cv::Mat &input_data, std::vector<cv::Mat> &outputs);

  [[nodiscard]] auto getInputShape() const -> std::vector<int64_t>;
  [[nodiscard]] auto getInputName() const -> std::string;
  [[nodiscard]] auto getOutputNames() const -> const std::vector<std::string> &;
  [[nodiscard]] auto getActiveProvider() const -> std::string;

private:
  [[nodiscard]] auto getBestProviders(std::string_view device) const
      -> std::vector<std::string>;

  void cacheModelMetadata();

  [[nodiscard]] auto createInputTensor(const float *data_f32,
                                       size_t element_count,
                                       const std::vector<int64_t> &shape,
                                       std::vector<uint16_t> &fp16_buf) const
      -> Ort::Value;

  std::string my_name_ = "OnnxRuntimeSession";
  std::unique_ptr<Ort::Session> session_;
  Ort::MemoryInfo memory_info_;

  Provider try_provider_{Provider::AUTO};
  std::string trt_cache_path_;
  std::string active_provider_;

  std::vector<int64_t> input_shape_;
  std::string input_name_;
  ONNXTensorElementDataType input_type_{ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};

  std::vector<std::string> output_names_;
  std::vector<const char *> output_name_ptrs_;
  size_t num_outputs_{0};
};

} // namespace yolo
