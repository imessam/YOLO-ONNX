cmake_minimum_required(VERSION 3.15...3.31)

project(YOLOLib VERSION 1.0
                DESCRIPTION "YOLO-ONNX Library"
                LANGUAGES CXX)

include(${CMAKE_CURRENT_LIST_DIR}/../cmake/common.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/../../libs/CMakeLists.txt)

set(YOLOLib_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/utils.cpp
  ${CMAKE_CURRENT_LIST_DIR}/onnx_runtime.cpp
  ${CMAKE_CURRENT_LIST_DIR}/yolo_model.cpp
)

if(NOT TARGET yolo_onnx)

  add_library(yolo_onnx STATIC ${YOLOLib_SOURCES})

  target_compile_features(yolo_onnx PUBLIC cxx_std_20)

  target_compile_definitions(yolo_onnx PUBLIC
    "SOURCE_ROOT_YOLO=${CMAKE_CURRENT_LIST_DIR}/../../"
  )

  target_include_directories(yolo_onnx PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../include>
    $<BUILD_INTERFACE:${libs_include_yolo_onnx}>
    $<BUILD_INTERFACE:${ONNXRUNTIME_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:include>
  )

  set(DEPS
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIBRARY}
    Threads::Threads
  )

  if(HAS_EXTERNAL_LOGGER_FOUND AND TARGET Logger::logger)
    target_compile_definitions(yolo_onnx PUBLIC HAS_EXTERNAL_LOGGER=1)
    list(APPEND DEPS Logger::logger)
  endif()

  target_link_libraries(yolo_onnx PUBLIC ${DEPS})

  if(YOLO_CLANG_TIDY_CMD)
    set_target_properties(yolo_onnx PROPERTIES
      CXX_CLANG_TIDY "${YOLO_CLANG_TIDY_CMD}"
    )
  endif()

  install(TARGETS yolo_onnx
    EXPORT yolo_onnxTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
  )

  install(DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/../include/
    DESTINATION include
  )

  install(DIRECTORY ${libs_include_yolo_onnx}/
    DESTINATION include
  )

endif()
