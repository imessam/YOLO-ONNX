cmake_minimum_required(VERSION 3.15...3.31)

get_filename_component(YOLO_PROJECT_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)

include(${YOLO_PROJECT_ROOT}/libs/CMakeLists.txt)
include(${YOLO_PROJECT_ROOT}/cpp/cmake/common.cmake)

set(YOLOLib_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/utils.cpp
  ${CMAKE_CURRENT_LIST_DIR}/yolo_model.cpp
)

if(NOT TARGET yolo_onnx)
  add_library(yolo_onnx STATIC ${YOLOLib_SOURCES})

  target_compile_features(yolo_onnx PUBLIC cxx_std_23)

  target_compile_definitions(yolo_onnx PUBLIC
    "SOURCE_ROOT_YOLO=${YOLO_PROJECT_ROOT}/"
  )

  target_include_directories(yolo_onnx PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../include>
    $<INSTALL_INTERFACE:include>
  )

  foreach(_lib_include_dir
  ${libs_include_yolo_onnx})
  message("including : ${_lib_include_dir}")
  target_include_directories(yolo_onnx PUBLIC
        ${_lib_include_dir}
      )
  endforeach()

  target_link_libraries(yolo_onnx PUBLIC ${libs_targets_yolo_onnx})

  if(YOLO_IS_STANDALONE)
    set(_yolo_install_targets
      yolo_onnx
      detection_data
      onnx_runtime_wrapper
    )
    if(TARGET external_logger)
      list(APPEND _yolo_install_targets external_logger)
    endif()
    install(TARGETS ${_yolo_install_targets}
      EXPORT yolo_onnxTargets
      ARCHIVE DESTINATION lib
      LIBRARY DESTINATION lib
      RUNTIME DESTINATION bin
      INCLUDES DESTINATION include
    )
    install(DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/../include/
      DESTINATION include
    )
  endif()
endif()
