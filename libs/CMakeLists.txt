include_guard(GLOBAL)
cmake_minimum_required(VERSION 3.15...3.31)


include(${CMAKE_CURRENT_LIST_DIR}/DetectionData/cpp/src/CMakeLists.txt)
include(${CMAKE_CURRENT_LIST_DIR}/OnnxRuntime/cpp/src/CMakeLists.txt)

set(libs_targets_yolo_onnx
  detection_data::detection_data
  onnx_runtime::onnx_runtime
)

set(libs_include_yolo_onnx
    ${CMAKE_CURRENT_LIST_DIR}/OnnxRuntime/cpp/include
    ${CMAKE_CURRENT_LIST_DIR}/OnnxRuntime/cpp/include/onnx_runtime
    ${CMAKE_CURRENT_LIST_DIR}/DetectionData/cpp/include
)
