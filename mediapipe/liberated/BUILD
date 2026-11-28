load("//mediapipe/framework/port:build_config.bzl", "mediapipe_proto_library")

licenses(["notice"])

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "HandTrackingCalculator",
    srcs = ["HandTrackingCalculator.cc"],
    hdrs = ["HandTrackingCalculator.h"],
    deps = [
        ":liberated_core",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework:memory_manager",
        "//mediapipe/framework:memory_manager_service",
        "//mediapipe/framework/api2:port",
        "//mediapipe/framework/formats:image",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/formats:rect_cc_proto",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:status",
        "@com_google_absl//absl/log:absl_log",
    ],
    alwayslink = 1,
)

# as seen in deps below, the pipeline-liberated dependencies are still scattered around
# by the original disparate locations of the original pipeline calculators they have been cored from.
cc_library(
    name = "liberated_core",
    srcs = [
        "hand_tracking.cc",
        "hand_tracking_debug.cc",
    ],
    hdrs = [
        "hand_tracking.h",
        "hand_tracking_debug.h",
    ],
    deps = [
        "//mediapipe/calculators/core:split_vector_calculator_core",
        "//mediapipe/calculators/tensor:image_to_tensor_calculator_core",
        "//mediapipe/calculators/tensor:image_to_tensor_utils",
        "//mediapipe/calculators/tensor:inference_runner_new",
        "//mediapipe/calculators/tensor:model_inference",
        "//mediapipe/calculators/tensor:tensors_to_classification_calculator_cc_proto",
        "//mediapipe/calculators/tensor:tensors_to_classification_calculator_core",
        "//mediapipe/calculators/tensor:tensors_to_detections_calculator_core",
        "//mediapipe/calculators/tensor:tensors_to_floats_calculator_core",
        "//mediapipe/calculators/tensor:tensors_to_landmarks_calculator_cc_proto",
        "//mediapipe/calculators/tensor:tensors_to_landmarks_calculator_core",
        "//mediapipe/calculators/tensor:tensors_to_world_landmarks_calculator_core",
        "//mediapipe/calculators/util:association_calculator_core",
        "//mediapipe/calculators/util:detection_letterbox_removal",
        "//mediapipe/calculators/util:detections_to_rects_calculator_core",
        "//mediapipe/calculators/util:landmark_letterbox_removal_calculator_core",
        "//mediapipe/calculators/util:landmark_projection_calculator_cc_proto",
        "//mediapipe/calculators/util:landmark_projection_calculator_core",
        "//mediapipe/calculators/util:rect_transformation_calculator_core",
        "//mediapipe/calculators/util:world_landmark_projection_calculator_core",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework:memory_manager",
        "//mediapipe/framework:memory_manager_service",
        "//mediapipe/framework/api2:port",
        "//mediapipe/framework/formats:classification_cc_proto",
        "//mediapipe/framework/formats:image",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/formats:rect_cc_proto",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:status",
        "//mediapipe/modules/hand_landmark/calculators:hand_landmarks_to_rect_calculator_core",
        "@com_google_absl//absl/log:absl_log",
    ],
    alwayslink = 1,
)

# Graph-independent adapter around MediaPipe's Face Geometry implementation.
cc_library(
    name = "face_geometry_estimator",
    srcs = ["face_geometry_estimator.cc"],
    hdrs = ["face_geometry_estimator.h"],
    deps = [
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/formats:matrix_data_cc_proto",
        "//mediapipe/framework/port:status",
        "//mediapipe/tasks/cc/vision/face_geometry/libs:geometry_pipeline",
        "//mediapipe/tasks/cc/vision/face_geometry/libs:geometry_pipeline_metadata_loader",
        "//mediapipe/tasks/cc/vision/face_geometry/proto:environment_cc_proto",
        "//mediapipe/tasks/cc/vision/face_geometry/proto:face_geometry_cc_proto",
        "@com_google_absl//absl/status:statusor",
    ],
)

# Graph-free face tracking is a separate artifact from hand tracking. Both use
# the generalized calculator cores above, but consumers of this target do not
# link the hand API or hand model assets.
cc_library(
    name = "face_liberated_core",
    srcs = ["face_tracking.cc"],
    hdrs = ["face_tracking.h"],
    deps = [
        ":face_geometry_estimator",
        "//mediapipe/calculators/tensor:image_to_tensor_calculator_core",
        "//mediapipe/calculators/tensor:image_to_tensor_utils",
        "//mediapipe/calculators/tensor:model_inference",
        "//mediapipe/calculators/tensor:tensors_to_detections_calculator_core",
        "//mediapipe/calculators/tensor:tensors_to_floats_calculator_core",
        "//mediapipe/calculators/tensor:tensors_to_landmarks_calculator_cc_proto",
        "//mediapipe/calculators/tensor:tensors_to_landmarks_calculator_core",
        "//mediapipe/calculators/util:association_calculator_core",
        "//mediapipe/calculators/util:detections_to_rects_calculator_core",
        "//mediapipe/calculators/util:landmark_projection_calculator_core",
        "//mediapipe/calculators/util:rect_transformation_calculator_core",
        "//mediapipe/framework:memory_manager",
        "//mediapipe/framework/formats:detection_cc_proto",
        "//mediapipe/framework/formats:image",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/formats:rect_cc_proto",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:status",
        "@com_google_absl//absl/status:statusor",
    ],
    alwayslink = 1,
)

cc_test(
    name = "face_geometry_estimator_test",
    srcs = ["face_geometry_estimator_test.cc"],
    data = [
        "//mediapipe/tasks/cc/vision/face_geometry/data:geometry_pipeline_metadata_landmarks",
    ],
    deps = [
        ":face_geometry_estimator",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_binary(
    name = "face_geometry_parity_reference",
    srcs = ["face_geometry_parity_reference.cc"],
    data = [
        "//mediapipe/tasks/cc/vision/face_geometry/data:geometry_pipeline_metadata_landmarks",
    ],
    deps = [
        ":face_geometry_estimator",
        "//mediapipe/examples/desktop:face_tracking_output_cc_proto",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/tasks/cc/vision/face_geometry/libs:geometry_pipeline_metadata_loader",
        "//mediapipe/tasks/cc/vision/face_geometry/libs:procrustes_solver",
        "//mediapipe/tasks/cc/vision/face_geometry/proto:geometry_pipeline_metadata_cc_proto",
        "@com_google_protobuf//:protobuf",
        "@eigen//:eigen3",
    ],
)

# Shared CPU inference runtime and model assets for the Rust trackers.
cc_binary(
    name = "libnui_tflite.so",
    srcs = ["tflite_bridge.cc"],
    data = [
        "//mediapipe/modules/face_detection:face_detection_short_range.tflite",
        "//mediapipe/modules/face_landmark:face_landmark.tflite",
        "//mediapipe/modules/face_landmark:face_landmark_with_attention.tflite",
        "//mediapipe/tasks/cc/vision/face_geometry/data:geometry_pipeline_metadata_landmarks",
    ],
    linkopts = [
        "-Wl,--no-as-needed",
        "-Wl,-soname,libnui_tflite.so",
    ],
    linkshared = True,
    deps = [
        "//mediapipe/examples/desktop:nui_mediapipe_source_provenance",
        "//mediapipe/util/tflite/operations:landmarks_to_transform_matrix",
        "//mediapipe/util/tflite/operations:transform_landmarks",
        "//mediapipe/util/tflite/operations:transform_tensor_bilinear",
        "@org_tensorflow//tensorflow/lite/c:c_api",
        "@org_tensorflow//tensorflow/lite/c:c_api_experimental",
        "@org_tensorflow//tensorflow/lite/delegates/xnnpack:xnnpack_delegate",
    ],
)
