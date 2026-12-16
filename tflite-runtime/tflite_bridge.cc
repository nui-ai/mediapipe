#include <cstdint>

#include "attention_ops/landmarks_to_transform_matrix.h"
#include "attention_ops/transform_landmarks.h"
#include "attention_ops/transform_tensor_bilinear.h"
#include "source_provenance.h"
#include "tensorflow/lite/c/c_api_experimental.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"

// Register the three custom operators required by the Attention face landmark model.
// TensorFlow Lite owns copies of the registrations and invokes the C++ kernels.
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

// Initialize delegate options here so Rust can pass only the thread count.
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
