# Building TensorFlow Lite for hand and face landmark inference

This CMake project builds `libnui_tflite.so`, the library that runs hand and face
model inference for `nui-mediapipe`. It includes the TensorFlow Lite C API, the
XNNPACK CPU delegate, and the three custom operators used by the Attention face
model. The staging script copies the two checked-in hand models and downloads
the three checksum-pinned face models into the bundle.

## Why we build the pinned runtime from source

The Attention face model requires three version-2 CPU operators:
`Landmarks2TransformMatrix`, `TransformTensorBilinear`, and `TransformLandmarks`.
The MediaPipe kernels use attribute parsers added by our TensorFlow patch. The
native bridge registers those kernels with TFLite and creates the XNNPACK
delegate using the TFLite headers from the same build. Building them together
gives Rust callers one shared library with the TFLite C API and the MediaPipe
entry points they need. A stock upstream TFLite binary lacks those MediaPipe
entry points and patched parsers. [Bridge](../tflite_bridge.cc) · [TensorFlow patch](../../../third_party/org_tensorflow_custom_ops.diff)

TensorFlow Lite and XNNPACK both affect model outputs and inference speed. The
CMake build uses the TensorFlow, XNNPACK, cpuinfo, and pthreadpool revisions
selected for the Bazel reference build. cpuinfo detects the CPU features used
to select kernels at runtime, and pthreadpool supplies their worker threads.
FXdiv and FP16 supply headers from the revisions selected by the pinned
TensorFlow checkout's Bazel configuration. The pinned TensorFlow CMake project
selects the remaining dependencies, including Abseil, Eigen, and FlatBuffers.
These choices keep a clean build from picking up a newer upstream release
silently. CMake verifies the checksums of the archives declared here. [MediaPipe WORKSPACE](../../../WORKSPACE) · [CMake source pins](CMakeLists.txt)

With these pins, the CMake build matched the Bazel runtime bit for bit on the
verifier inputs for all five models and on a captured Attention input. When
evaluating a dependency update, use the comparison below to check model outputs
and invocation time. A prebuilt bundle can give consumers the same runtime by
packaging the verified library and models from this build for the target platform.

## Build and test

Run from the MediaPipe checkout. The Linux build uses CMake 3.24 or later, Ninja, a C++17 compiler, Git, patch, and Python 3. The first configure downloads the native dependencies. The Rust checker is an example in the [tracking crate](../../../rust/mediapipe_tracking/README.md).

```sh
build_dir=/tmp/nui-tflite-build
bundle_dir=/tmp/nui-tflite-bundle
cmake -S mediapipe/liberated/tflite_runtime -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$build_dir" --target nui_tflite --parallel 8
cmake --install "$build_dir" --prefix "$bundle_dir"
cmake -DNUI_MODEL_ROOT="$bundle_dir" -P mediapipe/liberated/tflite_runtime/stage_models.cmake
cargo run --locked --release --example tflite-runtime-check -- \
  "$bundle_dir/lib/libnui_tflite.so" "$bundle_dir"
```

The Rust checker loads the shared library, resolves the tracking runtime's C entry points, and invokes all five models with XNNPACK. It checks output tensor lengths, finite values, and repeatability. For Attention it registers the three existing custom operators before creating the interpreter.

The CMake install and Cargo's `bundled-runtime` build also stage `licenses/`
with the OpenCV attribution, native license texts, and corresponding Eigen
source. [License inventory and packaging handoff](LICENSES.md) · [OpenCV attribution](../../../third_party/licenses/opencv-4.10.0/README.md)

## Compare with a reference

Pass a previously built runtime as a third argument. The optional fourth argument is a captured little-endian float32 Attention input tensor with shape `[1, 192, 192, 3]`.

```sh
taskset -c 0 cargo run --locked --release --example tflite-runtime-check -- \
  "$bundle_dir/lib/libnui_tflite.so" "$bundle_dir" "$reference_library" "$attention_tensor"
```

The checker compares outputs for the same input and fails if any value differs by more than `1e-5 + 1e-5 × abs(reference)`. It reports the count of different float encodings and warmed median invocation time, including the tensor copies. The checker can run with just the installed bundle.
