# Building TensorFlow Lite for this Crate

`nui-mediapipe` uses TensorFlow, as the shared library `libnui_tflite.so`, to run hand and face
inference models. CMake compiles and links this library from TensorFlow Lite,
the XNNPACK CPU delegate, and the MediaPipe bridge and Attention kernels. A
runtime bundle gives Rust applications that library alongside the five model
files they use for inference.

## Why we build the C/C++ runtime from source

The Attention face model requires three version-2 CPU operators:
`Landmarks2TransformMatrix`, `TransformTensorBilinear`, and `TransformLandmarks`.
When CMake fetches TensorFlow, it applies the MediaPipe patch that supplies the
attribute parsers these kernels use. The bridge registers the kernels with
the TensorFlow Lite interpreter and creates the XNNPACK delegate using the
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

The [MediaPipe native sources archive](https://github.com/nui-ai/mediapipe-native-sources)
backs up the exact TensorFlow Lite and XNNPACK revisions pinned by this CMake
build, their transitive sources, and the downloaded face models. It keeps the
original download bytes for checksum verification if upstream changes or
removes a file. Use the archive capture that matches the native build inputs
for your MediaPipe revision. The archive documents how to rebuild offline.

## Building and Testing

Run the commands from the MediaPipe repository root. The Linux build uses
CMake 3.24 or later, Ninja, a C compiler, a compiler with C++17 support, Git,
`patch`, and Python 3. A clean CMake configure fetches the native dependency
sources. The model-staging script copies the two checked-in hand models and
downloads the three checksum-pinned face models when needed.
[Model staging script](stage_models.cmake)

### Building the linked runtime with Cargo

Enable `bundled-runtime` for Rust callers that use `tflite::Runtime::linked()`.

```sh
cargo build --locked --release --features bundled-runtime
```

The build script configures `native/` with `OUT_DIR/tflite-build` as the CMake
build directory. `OUT_DIR` is the output directory Cargo assigns to the build
script. After CMake builds the shared library, the script stages it with the
five model files, license notices, and face pose metadata generated from
`assets/face_geometry/` in `OUT_DIR/tracking_bundle`. The script tells Cargo
to link against the staged library. Core reads the library directory and model
root from Cargo's dependency metadata when it builds its applications.
[Native build script](../native_build.rs) · [Rust caller setup](../docs/usage.md)

When the cached CMake source directory points at another checkout, the build
script passes `--fresh` to CMake to reset the configuration and logs both source
paths. Use Cargo's `-vv` to see the warning when MediaPipe is a dependency.

### Building and Verifying only the Cmake bundle

Use this path to supply a library path and model root to a caller that loads
the runtime explicitly. CMake installs the library at `lib/libnui_tflite.so`
under the bundle directory. The model-staging script puts the five models
under `mediapipe/modules/` in that same directory.

```sh
work_dir=$(mktemp -d)
build_dir="$work_dir/build"
bundle_dir="$work_dir/bundle"
cmake -S native -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$build_dir" --target nui_tflite --parallel 8
cmake --install "$build_dir" --prefix "$bundle_dir"
cmake -DNUI_MODEL_ROOT="$bundle_dir" -P native/stage_models.cmake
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

Both build paths stage `licenses/` with the OpenCV attribution, native
license texts, and corresponding Eigen source.
[License inventory and packaging handoff](LICENSES.md) · [OpenCV attribution](../third_party/licenses/opencv-4.10.0/README.md)
