cmake_minimum_required(VERSION 3.15...3.31)

project(YOLOONNXTest VERSION 1.0
                     DESCRIPTION "YOLO-ONNX Test"
                     LANGUAGES CXX)

include(${CMAKE_CURRENT_LIST_DIR}/../cmake/common.cmake)

add_executable(
  generate_onnx
  ${CMAKE_CURRENT_LIST_DIR}/generate_onnx.cpp
)
target_include_directories(generate_onnx PUBLIC ${CMAKE_CURRENT_LIST_DIR}/../include)
target_link_libraries(generate_onnx PRIVATE yolo_onnx)

add_executable(
  test_utils
  ${CMAKE_CURRENT_LIST_DIR}/test_utils.cpp
)
target_include_directories(test_utils PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../include)
target_link_libraries(test_utils PRIVATE yolo_onnx GTest::gtest GTest::gtest_main)

add_executable(
  test_model
  ${CMAKE_CURRENT_LIST_DIR}/test_model.cpp
)
target_include_directories(test_model PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../include)
target_link_libraries(test_model PRIVATE yolo_onnx GTest::gtest GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(test_utils)
gtest_discover_tests(test_model)
