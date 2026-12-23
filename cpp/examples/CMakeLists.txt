cmake_minimum_required(VERSION 3.15...3.31)
project(yolo_examples)

include(${CMAKE_CURRENT_LIST_DIR}/../cmake/common.cmake)

add_executable(yolo_image_inference image_inference.cpp)
target_link_libraries(yolo_image_inference PRIVATE yolo_onnx)
target_include_directories(yolo_image_inference PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../include)

add_executable(yolo_video_inference video_inference.cpp)
target_link_libraries(yolo_video_inference PRIVATE yolo_onnx)
target_include_directories(yolo_video_inference PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../include)

add_executable(yolo_demo demo.cpp)
target_link_libraries(yolo_demo PRIVATE yolo_onnx)
target_include_directories(yolo_demo PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../include)
