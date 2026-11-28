# Face geometry numerical parity

This experiment compares the graph-free C++ face-pose estimator and weighted Procrustes solver against a Rust implementation using nalgebra. Both read the same canonical-face metadata. The reference runner takes recorded `FaceTrackingOutputData` protobufs as input, so the experiment starts at the landmarks.

## Run the comparison

From the MediaPipe repository root, set `base_pb` and `attention_pb` to the paths of the recorded 468- and 478-point outputs. Supply the actual dimensions of the recordings. This example uses the 1280×720 liberation clip and the tracker's default 63° vertical field of view.

```sh
bazel build -c opt --define MEDIAPIPE_DISABLE_GPU=1 --define OPENCV=source \
  //mediapipe/liberated:face_geometry_parity_reference

corpus="$(mktemp)"
assets="$PWD/bazel-bin"
metadata="$assets/mediapipe/tasks/cc/vision/face_geometry/data/geometry_pipeline_metadata_landmarks.binarypb"
taskset -c 0 "$assets/mediapipe/liberated/face_geometry_parity_reference" \
  "$assets" "$corpus" 1280 720 "$base_pb" "$attention_pb"
taskset -c 0 cargo run --locked --release --example face_geometry_parity -- \
  "$metadata" "$corpus"
```

The Rust build uses the vendored `protoc` to generate types for the metadata schema. The parity executable and Core's face tracker use the same estimator from `nui-mediapipe`. The reference runner writes the input landmarks and expected C++ results to the corpus. It adds mirrored, portrait, compact, near-cutoff and invalid-frame pose cases, plus synthetic similarity fits.

The comparison requires matching pose, no-pose and error outcomes. Its provisional thresholds for a returned pose are 0.01° for rotation, `1e-4` for relative scale and `0.005 cm + 1e-5 × |reference translation|` for translation. It reports the largest elementwise matrix difference as well. The synthetic `above-cutoff` case spans only a few pixels and falls outside Core's operating range. For that case the comparison checks the outcome and pose validity and reports the numerical differences as a diagnostic. Both executables time successful cases after warmup and report the median of seven batches of 3,000 calls. Use the same CPU for both runs.

## Initial result on the liberation clip

All 1,713 recorded faces passed. The largest differences were 0.000130° in rotation, `1.94e-6` in relative scale and 0.000182 cm in translation. The compact and below-cutoff inputs returned no pose in both implementations.

The full replay across three recordings compared 8,240 accepted poses. The largest differences were 0.000193° in rotation, `1.94e-6` in relative scale, and 0.000205 cm in translation.

For the synthetic sample just above the compactness cutoff, both implementations returned a pose. C++ put the face at 7,488.972 cm of depth and Rust at 7,490.403 cm, a 1.432 cm difference. An independent float64 calculation using weighted centered point clouds and NumPy SVD put the same input at 7,490.375 cm.

| Warm median on the i7-14700 | C++ | Rust |
| --- | ---: | ---: |
| Single weighted fit | 8.04 µs | 0.425 µs |
| Pose estimate from recorded landmarks | 77.4 µs | 4.01 µs |

These timings compare the implementations as written. The Rust fit caches the canonical terms for its 33 weighted vertices. The C++ estimator also builds a canonical-local mesh internally when returning a pose. The timed regions begin with in-memory landmarks or metric targets.
