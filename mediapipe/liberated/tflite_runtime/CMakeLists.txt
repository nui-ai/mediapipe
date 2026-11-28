cmake_minimum_required(VERSION 3.24)
project(nui_tflite_runtime LANGUAGES C CXX)

# See README.md#why-we-build-the-pinned-runtime-from-source for the dependency rationale.
include(FetchContent)

get_filename_component(MEDIAPIPE_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(TENSORFLOW_SOURCE_DIR "" CACHE PATH "TensorFlow checkout with the MediaPipe custom-op patch applied")
if(NOT TENSORFLOW_SOURCE_DIR)
  find_program(PATCH_EXECUTABLE patch REQUIRED)
  # Use the same TensorFlow revision and CPU custom-op sources as WORKSPACE.
  FetchContent_Declare(nui_tensorflow
    URL https://github.com/tensorflow/tensorflow/archive/5329ec8dd396487982ef3e743f98c0195af39a6b.tar.gz
    URL_HASH SHA256=eb1f8d740d59ea3dee91108ab1fc19d91c4e9ac2fd17d9ab86d865c3c43d81c9
    PATCH_COMMAND "${CMAKE_COMMAND}"
      "-DPATCH_EXECUTABLE=${PATCH_EXECUTABLE}"
      "-DPATCH_FILE=${MEDIAPIPE_SOURCE_DIR}/third_party/org_tensorflow_custom_ops.diff"
      -P "${CMAKE_CURRENT_LIST_DIR}/patch_tensorflow.cmake"
  )
  FetchContent_Populate(nui_tensorflow)
  set(TENSORFLOW_SOURCE_DIR "${nui_tensorflow_SOURCE_DIR}")
endif()

# MediaPipe's WORKSPACE selects newer delegate dependencies than this TensorFlow
# revision uses by default. Keep the inference-sensitive pins aligned.
FetchContent_Declare(xnnpack
  URL https://github.com/google/XNNPACK/archive/5ff876e4f88f4bec7a3ec853c366a33c8f797fb5.zip
  URL_HASH SHA256=72549a5af09ee22204904fc93d35d2a19351e32a46f26c4838dda005824e3576
)
FetchContent_Declare(cpuinfo
  URL https://github.com/pytorch/cpuinfo/archive/8df44962d437a0477f07ba6b8843d0b6a48646a4.zip
  URL_HASH SHA256=e2bd8049d29dfbed675a0bc7c01947f8b8bd3f17f706b827d3f6c1e5c64dd8c3
  SOURCE_DIR "${CMAKE_BINARY_DIR}/cpuinfo"
)
FetchContent_Declare(nui_pthreadpool
  URL https://github.com/google/pthreadpool/archive/b92447772365661680f486e39a91dfe6675adafc.zip
  URL_HASH SHA256=745e56516d6a58d183eb33d9017732d87cff43ce9f78908906f9faa52633e421
  SOURCE_SUBDIR source-only
)
FetchContent_Declare(nui_fxdiv
  URL https://github.com/Maratyszcza/FXdiv/archive/63058eff77e11aa15bf531df5dd34395ec3017c8.zip
  URL_HASH SHA256=3d7b0e9c4c658a84376a1086126be02f9b7f753caa95e009d9ac38d11da444db
  SOURCE_SUBDIR source-only
)
FetchContent_Declare(nui_fp16
  URL https://github.com/Maratyszcza/FP16/archive/4dfe081cf6bcd15db339cf2680b9281b8451eeb3.zip
  URL_HASH SHA256=d973501a40c55126b31accc2d9f08d931ec3cc190c0430309a5e341d3c0ce32a
  SOURCE_SUBDIR source-only
)
FetchContent_MakeAvailable(nui_pthreadpool nui_fxdiv nui_fp16)
set(PTHREADPOOL_SOURCE_DIR "${nui_pthreadpool_SOURCE_DIR}")
set(FXDIV_SOURCE_DIR "${nui_fxdiv_SOURCE_DIR}")
set(FP16_SOURCE_DIR "${nui_fp16_SOURCE_DIR}")

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(BUILD_SHARED_LIBS OFF)
set(TFLITE_C_BUILD_SHARED_LIBS OFF)
set(TFLITE_ENABLE_GPU OFF)
set(TFLITE_ENABLE_XNNPACK ON)
set(TFLITE_ENABLE_NNAPI OFF)
add_subdirectory("${TENSORFLOW_SOURCE_DIR}/tensorflow/lite/c" tensorflow-lite-c EXCLUDE_FROM_ALL)

set(attention_ops "${MEDIAPIPE_SOURCE_DIR}/mediapipe/util/tflite/operations")
set(attention_attributes "${TENSORFLOW_SOURCE_DIR}/tensorflow/lite/delegates/gpu/common/mediapipe")
add_library(nui_tflite SHARED
  "${MEDIAPIPE_SOURCE_DIR}/mediapipe/liberated/tflite_bridge.cc"
  "${attention_ops}/landmarks_to_transform_matrix.cc"
  "${attention_ops}/transform_landmarks.cc"
  "${attention_ops}/transform_tensor_bilinear.cc"
  "${attention_attributes}/landmarks_to_transform_matrix.cc"
  "${attention_attributes}/transform_landmarks.cc"
  "${attention_attributes}/transform_tensor_bilinear.cc"
)
target_compile_features(nui_tflite PRIVATE cxx_std_17)
target_include_directories(nui_tflite PRIVATE "${MEDIAPIPE_SOURCE_DIR}" "${nui_fp16_SOURCE_DIR}/include")
target_link_libraries(nui_tflite PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,tensorflowlite_c>")

# The patched TensorFlow files contain both CPU attribute parsing and GPU graph parsing.
# The CPU runtime links only the code used by its exported C interface.
target_compile_options(nui_tflite PRIVATE -ffunction-sections -fdata-sections)
set(exports "${CMAKE_CURRENT_LIST_DIR}/runtime.exports")
target_link_options(nui_tflite PRIVATE "LINKER:--gc-sections" "LINKER:-z,defs" "LINKER:--version-script=${exports}")
set_property(TARGET nui_tflite APPEND PROPERTY LINK_DEPENDS "${exports}")

find_package(Git QUIET)
if(Git_FOUND)
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${MEDIAPIPE_SOURCE_DIR}" rev-parse HEAD
    OUTPUT_VARIABLE revision OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET
  )
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${MEDIAPIPE_SOURCE_DIR}" status --porcelain
    OUTPUT_VARIABLE changes OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET
  )
  if(revision MATCHES "^[0-9a-f]+$")
    if(changes)
      set(dirty 1)
    else()
      set(dirty 0)
    endif()
    target_compile_definitions(nui_tflite PRIVATE
      NUI_AI_MEDIAPIPE_SOURCE_COMMIT=${revision} NUI_AI_MEDIAPIPE_SOURCE_DIRTY=${dirty}
    )
  endif()
endif()

install(TARGETS nui_tflite LIBRARY DESTINATION lib)
include(runtime_licenses.cmake)
