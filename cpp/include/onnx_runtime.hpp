#pragma once

#include "onnx_runtime/onnx_runtime.hpp"

namespace yolo {

using onnx_rt::OnnxError;
using onnx_rt::OnnxRuntimeSession;
using onnx_rt::OnnxUtils;
using onnx_rt::Provider;
using onnx_rt::TrtProfileConfig;

} // namespace yolo
