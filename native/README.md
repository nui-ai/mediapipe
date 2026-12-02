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
entry points and patched parsers. [Bridge](tflite_bridge.cc) · [TensorFlow patch](../third_party/org_tensorflow_custom_ops.diff)

TensorFlow Lite and XNNPACK both affect model outputs and inference speed. The
CMake build uses the TensorFlow, XNNPACK, cpuinfo, and pthreadpool revisions
selected for the historical Bazel reference build at `fd4ea5ff3`. cpuinfo
detects the CPU features used to select kernels at runtime, and pthreadpool
supplies their worker threads.
FXdiv and FP16 supply headers from the revisions selected by the pinned
TensorFlow checkout's Bazel configuration. The pinned TensorFlow CMake project
selects the remaining dependencies, including Abseil, Eigen, and FlatBuffers.
These choices keep a clean build from picking up a newer upstream release
silently. CMake verifies the checksums of the archives declared here.
[CMake source pins](CMakeLists.txt)

With these pins, the CMake build matched the historical Bazel runtime bit for
bit on test inputs for all five models and on a captured Attention input.
Commit `fd4ea5ff3` contains that two-runtime verifier. A prebuilt bundle can
give consumers the same runtime by packaging the verified library and models
from this build for the target platform.

## Backup for pinned native build inputs

The [MediaPipe native sources archive](https://github.com/nui-ai/mediapipe-native-sources)
backs up the exact TensorFlow Lite and XNNPACK revisions pinned by this CMake
build, their transitive sources, and the downloaded face models. It keeps the
original download bytes for checksum verification if upstream changes or
removes a file. Use the archive capture that matches the native build inputs
for your MediaPipe revision. The archive documents how to rebuild offline.

## Build and test

Run from the MediaPipe checkout. The Linux build uses CMake 3.24 or later,
Ninja, a C++17 compiler, Git, patch, and Python 3. The first configure
downloads the native dependencies. When Cargo reuses its output directory
for a different checkout, the build script passes `--fresh` to CMake to
reset the CMake configuration and logs the previous and current source paths.
Use Cargo's `-vv` to see that warning when MediaPipe is a Git dependency.
For a manual CMake build, pass `--fresh` when reusing a build directory from
a different source location.
[Tracking crate](../docs/usage.md)

```sh
build_dir=/tmp/nui-tflite-native-build
bundle_dir=/tmp/nui-tflite-bundle
cmake -S native -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$build_dir" --target nui_tflite --parallel 8
cmake --install "$build_dir" --prefix "$bundle_dir"
cmake -DNUI_MODEL_ROOT="$bundle_dir" -P native/stage_models.cmake
cargo run --locked --release --example tflite-runtime-check -- \
  "$bundle_dir/lib/libnui_tflite.so" "$bundle_dir"
```

The Rust checker loads the shared library, resolves the tracking runtime's C
entry points, and invokes all five models with XNNPACK. It checks output tensor
lengths, finite values, and repeatability. For Attention it registers the three
custom operators before creating the interpreter. Cargo's `bundled-runtime`
feature also stages the face pose metadata generated from the assets in
`assets/face_geometry/`. It places the binary in the bundle path used by Core.

The CMake install and Cargo's `bundled-runtime` build also stage `licenses/`
with the OpenCV attribution, native license texts, and corresponding Eigen
source. [License inventory and packaging handoff](LICENSES.md) · [OpenCV attribution](../third_party/licenses/opencv-4.10.0/README.md)
