cmake_minimum_required(VERSION 3.15...3.31)

project(YOLOONNX VERSION 1.0
                 DESCRIPTION "YOLO-ONNX"
                 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "Setting build type to 'Release' as none was specified.")
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

option(ENABLE_TESTS "Enable C++ tests" OFF)
option(ENABLE_BENCHMARKS "Enable C++ benchmarks" ON)
option(ENABLE_EXAMPLES "Enable C++ examples" ON)

include(${CMAKE_CURRENT_LIST_DIR}/cmake/common.cmake)

include(CTest)
include(CMakePackageConfigHelpers)

add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/src)

if(ENABLE_EXAMPLES)
  add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/examples)
endif()

if(ENABLE_BENCHMARKS)
  add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/benchmarks)
endif()

if(ENABLE_TESTS)
  add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/tests)
endif()

set(YOLO_ONNX_CMAKE_DIR lib/cmake/yolo_onnx)

install(EXPORT yolo_onnxTargets
  NAMESPACE yolo_onnx::
  DESTINATION ${YOLO_ONNX_CMAKE_DIR}
)

configure_package_config_file(
  ${CMAKE_CURRENT_LIST_DIR}/cmake/yolo_onnxConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/yolo_onnxConfig.cmake
  INSTALL_DESTINATION ${YOLO_ONNX_CMAKE_DIR}
)

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/yolo_onnxConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/yolo_onnxConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/yolo_onnxConfigVersion.cmake
  DESTINATION ${YOLO_ONNX_CMAKE_DIR}
)
