#include <cstdint>

#include "mediapipe/examples/desktop/nui_mediapipe_source_provenance.h"
#include "mediapipe/util/tflite/operations/landmarks_to_transform_matrix.h"
#include "mediapipe/util/tflite/operations/transform_landmarks.h"
#include "mediapipe/util/tflite/operations/transform_tensor_bilinear.h"
#include "tensorflow/lite/c/c_api_experimental.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"

// TFLite owns copies of the registrations and invokes the existing C++ kernels.
extern "C" void nui_tflite_register_attention_ops(
    TfLiteInterpreterOptions* options) {
  namespace ops = hand_tracking_mp_lean::tflite_operations;
  TfLiteInterpreterOptionsAddCustomOp(
      options, "Landmarks2TransformMatrix",
      ops::RegisterLandmarksToTransformMatrixV2(), 2, 2);
  TfLiteInterpreterOptionsAddCustomOp(
      options, "TransformTensorBilinear",
      ops::RegisterTransformTensorBilinearV2(), 2, 2);
  TfLiteInterpreterOptionsAddCustomOp(
      options, "TransformLandmarks", ops::RegisterTransformLandmarksV2(), 2, 2);
}

// Keep the version-specific delegate options layout on the native side.
extern "C" TfLiteDelegate* nui_tflite_create_xnnpack(int32_t threads) {
  auto options = TfLiteXNNPackDelegateOptionsDefault();
  options.num_threads = threads;
  return TfLiteXNNPackDelegateCreate(&options);
}

// Report the source identity embedded in this loaded inference runtime.
extern "C" const char* nui_tflite_source_commit() {
  return nui_ai_mediapipe_source_provenance::SourceCommit();
}

extern "C" int nui_tflite_source_dirty() {
  return nui_ai_mediapipe_source_provenance::SourceDirty();
}

extern "C" int nui_tflite_built_by_core_build_rs() {
  return nui_ai_mediapipe_source_provenance::LibraryBuiltByCoreBuildRs();
}
