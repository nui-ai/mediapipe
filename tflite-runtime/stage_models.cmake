cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED NUI_MODEL_ROOT OR NUI_MODEL_ROOT STREQUAL "")
  message(FATAL_ERROR "Pass -DNUI_MODEL_ROOT=<directory> to choose the model asset root.")
endif()

get_filename_component(source "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(modules "${NUI_MODEL_ROOT}/mediapipe/modules")

foreach(model IN ITEMS
    palm_detection/palm_detection_full.tflite
    hand_landmark/hand_landmark_full.tflite
    face_detection/face_detection_short_range.tflite
    face_landmark/face_landmark.tflite
    face_landmark/face_landmark_with_attention.tflite)
  configure_file("${source}/mediapipe/modules/${model}" "${modules}/${model}" COPYONLY)
endforeach()

#[[
Historical downloader for the pinned face models. The build copies these files
from the checkout. Keep the old download commands as a reference for replacing
the checked-in assets.

function(stage_face_model model generation hash)
  set(destination "${modules}/${model}")
  if(EXISTS "${destination}")
    file(SHA256 "${destination}" existing_hash)
    if(existing_hash STREQUAL hash)
      return()
    endif()
  endif()
  get_filename_component(directory "${destination}" DIRECTORY)
  file(MAKE_DIRECTORY "${directory}")
  get_filename_component(filename "${model}" NAME)
  file(DOWNLOAD
    "https://storage.googleapis.com/mediapipe-assets/${filename}?generation=${generation}"
    "${destination}.download"
    TLS_VERIFY ON
    EXPECTED_HASH "SHA256=${hash}"
    TIMEOUT 60
    STATUS status
  )
  list(GET status 0 code)
  if(NOT code EQUAL 0)
    list(GET status 1 error)
    message(FATAL_ERROR "Could not stage ${model}: ${error}")
  endif()
  file(RENAME "${destination}.download" "${destination}")
endfunction()

stage_face_model(face_detection/face_detection_short_range.tflite 1677044301978921
  bbff11cebd1eb27a1e004cae0b0e63ec8c551cbf34a4451148b4908b8db3eca8)
stage_face_model(face_landmark/face_landmark.tflite 1676316347980492
  1055cb9d4a9ca8b8c688902a3a5194311138ba256bcc94e336d8373a5f30c814)
stage_face_model(face_landmark/face_landmark_with_attention.tflite 1676415468821650
  e06a804e0144f9929eda782122916b35d60c697c3c9344013ca2bbe76a6ce2b4)
]]
