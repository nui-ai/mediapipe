# A standalone CMake install copies the notices alongside the shared library.
# Cargo's build script installs the notices component and copies the library separately.
function(nui_install_notices dependency source)
  if(NOT IS_DIRECTORY "${source}")
    message(FATAL_ERROR "Source directory for ${dependency} notices is unavailable: ${source}")
  endif()
  set(files)
  foreach(file IN LISTS ARGN)
    list(APPEND files "${source}/${file}")
  endforeach()
  foreach(notice IN ITEMS NOTICE NOTICE.txt NOTICE.md)
    if(EXISTS "${source}/${notice}")
      list(APPEND files "${source}/${notice}")
    endif()
  endforeach()
  install(FILES ${files} DESTINATION "licenses/${dependency}" COMPONENT nui_tflite_notices)
endfunction()

# The FetchContent properties identify the sources used by TensorFlow's CMake build.
function(nui_install_fetched_notices dependency)
  FetchContent_GetProperties("${dependency}" SOURCE_DIR source)
  nui_install_notices("${dependency}" "${source}" ${ARGN})
endfunction()

nui_install_notices(mediapipe "${MEDIAPIPE_SOURCE_DIR}" LICENSE)
nui_install_notices(opencv-4.10.0 "${MEDIAPIPE_SOURCE_DIR}/third_party/licenses/opencv-4.10.0"
  README.md LICENSE types.cpp.NOTICE imgwarp.cpp.NOTICE)
nui_install_notices(tensorflow "${TENSORFLOW_SOURCE_DIR}" LICENSE)

nui_install_fetched_notices(xnnpack LICENSE)
nui_install_fetched_notices(cpuinfo LICENSE)
nui_install_notices(pthreadpool "${PTHREADPOOL_SOURCE_DIR}" LICENSE)
nui_install_notices(FXdiv "${FXDIV_SOURCE_DIR}" LICENSE)
nui_install_notices(FP16 "${FP16_SOURCE_DIR}" LICENSE)

nui_install_fetched_notices(abseil-cpp LICENSE)
nui_install_fetched_notices(farmhash COPYING)
nui_install_fetched_notices(fft2d readme2d.txt)
nui_install_fetched_notices(flatbuffers LICENSE)
nui_install_fetched_notices(gemmlowp LICENSE)
nui_install_fetched_notices(ml_dtypes LICENSE LICENSE.eigen)
nui_install_fetched_notices(ruy LICENSE)
FetchContent_GetProperties(neon2sse POPULATED has_neon2sse)
if(has_neon2sse)
  nui_install_fetched_notices(neon2sse LICENSE)
endif()
if(TARGET kleidiai)
  get_target_property(kleidiai_source kleidiai SOURCE_DIR)
  install(DIRECTORY "${kleidiai_source}/LICENSES/" DESTINATION licenses/kleidiai
    COMPONENT nui_tflite_notices)
endif()

FetchContent_GetProperties(eigen SOURCE_DIR eigen_source)
nui_install_notices(eigen "${eigen_source}"
  COPYING.MPL2 COPYING.README COPYING.APACHE COPYING.BSD COPYING.MINPACK)
configure_file("${CMAKE_CURRENT_LIST_DIR}/archive_eigen.cmake.in" archive_eigen.cmake @ONLY)
install(SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/archive_eigen.cmake" COMPONENT nui_tflite_notices)
install(FILES "${CMAKE_CURRENT_LIST_DIR}/LICENSES.md" DESTINATION licenses RENAME README.md
  COMPONENT nui_tflite_notices)
