# Standalone CPU tracking runtime

This CMake project builds `libnui_tflite.so` from the TensorFlow revision and XNNPACK dependency pins in MediaPipe's `WORKSPACE`. It builds the shared TFLite C interface, XNNPACK, and the three CPU Attention operators with the existing registration bridge. The model staging script places the two checked-in hand models and the three checksum-pinned face models under their usual MediaPipe paths.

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

## Compare with a reference

Pass a previously built runtime as a third argument. The optional fourth argument is a captured little-endian float32 Attention input tensor with shape `[1, 192, 192, 3]`.

```sh
taskset -c 0 cargo run --locked --release --example tflite-runtime-check -- \
  "$bundle_dir/lib/libnui_tflite.so" "$bundle_dir" "$reference_library" "$attention_tensor"
```

The checker compares outputs for the same input and fails if any value differs by more than `1e-5 + 1e-5 × abs(reference)`. It reports the count of different float encodings and warmed median invocation time, including the tensor copies. The checker can run with just the installed bundle.
