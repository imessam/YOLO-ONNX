include_guard(GLOBAL)
cmake_minimum_required(VERSION 3.15...3.31)

# OpenCV
find_package(OpenCV 4.0 REQUIRED)
if (OpenCV_FOUND)
    message(STATUS "OpenCV version: ${OpenCV_VERSION}")
    include_directories(${OpenCV_INCLUDE_DIRS})
else()
    message(FATAL_ERROR "OpenCV 4.0 not found")
endif ()
# !OpenCV