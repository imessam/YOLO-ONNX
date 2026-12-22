cmake_minimum_required(VERSION 3.15...3.31)
project(yolo_benchmarks)

include(${CMAKE_CURRENT_LIST_DIR}/../cmake/common.cmake)

add_executable(yolo_benchmark benchmark.cpp)
target_link_libraries(yolo_benchmark PRIVATE yolo_onnx)
target_include_directories(yolo_benchmark PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../include)
