# Building TensorFlow Lite for this Crate

This crate runs hand and face inference through `libnui_tflite.so`. CMake
builds the shared library with TensorFlow Lite, the XNNPACK CPU delegate, and
the three custom operators required by the Attention face landmark model.

Both build paths below put the shared library, five model files, and license
notices in one output directory, called the bundle.

## Why we build the C/C++ runtime from source

The Attention face model requires three version-2 CPU operators:
`Landmarks2TransformMatrix`, `TransformTensorBilinear`, and `TransformLandmarks`.
When CMake fetches TensorFlow, it applies the MediaPipe patch that supplies the
attribute parsers these kernels use. This crate's C++ bridge registers the
kernels with the TensorFlow Lite interpreter and creates the XNNPACK delegate using the
headers from the same build. `libnui_tflite.so` exports the TensorFlow Lite C
API and the bridge functions that Rust calls to set up inference.
[Bridge](tflite_bridge.cc) · [TensorFlow patch](../third_party/org_tensorflow_custom_ops.diff)

TensorFlow Lite and XNNPACK both affect model outputs and inference speed. The
CMake build uses the TensorFlow, XNNPACK, cpuinfo, and pthreadpool revisions
selected for the historical Bazel reference build at `fd4ea5ff3`. cpuinfo
detects the CPU features used to select kernels at runtime, and pthreadpool
supplies their worker threads.

FXdiv and FP16 supply headers from the revisions selected by the pinned
TensorFlow checkout's Bazel configuration. The pinned TensorFlow CMake project
selects the remaining dependencies, including Abseil, Eigen, and FlatBuffers.
The pins make clean builds use the same revisions. CMake checks the downloaded
archives against the checksums declared with the pins.
[CMake source pins](CMakeLists.txt)

With these pins, the CMake build matched the historical Bazel runtime bit for
bit on test inputs for all five models and on a captured Attention input.
Commit `fd4ea5ff3` contains that two-runtime verifier. A prebuilt bundle can
give consumers the same runtime by packaging the verified library and models
from this build for the target platform.

The options note compares ways to upgrade the runtime and ways to avoid a
C/C++ build altogether for inference.
[C/C++ build Requirement Options Going Forward](../docs/c-cpp-build-requirement-options-going-forward.md)

## The C/C++ Source Dependencies Archive

The [archive of TensorFlow Lite build inputs](https://github.com/nui-ai/mediapipe-native-sources)
backs up the exact TensorFlow Lite and XNNPACK revisions pinned by this CMake
build and their transitive sources. Historical captures include the three face
models that earlier builds downloaded. The archive keeps the original bytes
for checksum verification if upstream changes or removes a file. Use the capture
that matches the CMake build inputs for your MediaPipe revision. The archive
documents how to rebuild offline.

## Building and Testing

Run the commands from the MediaPipe repository root. The Linux build uses
CMake 3.24 or later, Ninja, a C compiler, a compiler with C++17 support, Git,
`patch`, and Python 3. A clean CMake configure fetches the pinned source
dependencies. The model-staging script copies all five model files from
`mediapipe/modules/` in this checkout into the runtime bundle.
[Model staging script](stage_models.cmake)

### Building the linked runtime with Cargo

Enable `bundled-runtime` for Rust callers that use `tflite::Runtime::linked()`.

```sh
cargo build --locked --release --features bundled-runtime
```

The build script configures `tflite-runtime/` and builds `libnui_tflite.so` in
`tflite-build/` under Cargo's build-output directory (`OUT_DIR`). It copies the
library into `OUT_DIR/tracking_bundle/lib/` for Cargo to link against.

The build script copies the checked-in models into
`OUT_DIR/tracking_bundle/mediapipe/modules/` and adds the face-pose metadata
generated from `assets/face_geometry/` and the license notices. Core receives
the library directory and the model root as separate paths through Cargo's
dependency metadata. Its trackers use the bundle directory as the default
model root at runtime.
[Cargo runtime build module](../tflite_runtime_build.rs) · [Rust caller setup](../docs/usage.md)

When the CMake cache records a different source directory, the build script
passes `--fresh` to CMake to reset the configuration and logs both source paths.
Use Cargo's `-vv` to see the warning when MediaPipe is a dependency.

### Building and Verifying only the Cmake bundle

Use this path to supply a library path and model root to a caller that loads
the runtime explicitly. CMake installs the library at `lib/libnui_tflite.so`
under the bundle directory. The model-staging script puts the five models
under `mediapipe/modules/` in that same directory.

```sh
work_dir=$(mktemp -d)
build_dir="$work_dir/build"
bundle_dir="$work_dir/bundle"
cmake -S tflite-runtime -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$build_dir" --target nui_tflite --parallel 8
cmake --install "$build_dir" --prefix "$bundle_dir"
cmake -DNUI_MODEL_ROOT="$bundle_dir" -P tflite-runtime/stage_models.cmake
```

For a manual build directory previously configured from a different checkout,
add `--fresh` to the first CMake command.

Run the Rust smoke checker with the installed library path and the bundle
directory as its model root.

```sh
cargo run --locked --release --example tflite-runtime-check -- \
  "$bundle_dir/lib/libnui_tflite.so" "$bundle_dir"
```

The checker loads the supplied library, runs all five models with XNNPACK,
and checks output tensor lengths, finite values, and repeatability on
synthetic inputs. For Attention, the bridge registers the three custom
operators before the interpreter is created.
[Smoke checker source](../examples/tflite-runtime-check.rs)

Both build paths stage `licenses/` with the OpenCV attribution, license texts
for the shared library's dependencies, and corresponding Eigen source.
[License inventory and packaging handoff](LICENSES.md) · [OpenCV attribution](../third_party/licenses/opencv-4.10.0/README.md)
