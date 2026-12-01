# Face geometry numerical parity

This experiment compares the graph-free C++ face-pose estimator and weighted Procrustes solver against a Rust implementation using nalgebra. Both read the same canonical-face metadata. The reference runner takes recorded `FaceTrackingOutputData` protobufs as input, so the experiment starts at the landmarks.

## Run the comparison

Run from the MediaPipe repository root. For a new clip, generate the 468- and
478-point outputs with the C++ face tracker. Both pose estimators will receive
the same saved landmarks. Set `bundle_dir` to the staged model root.
The pose reference uses the tracker's default 63° vertical field of view.
[Build and stage the models](../../mediapipe/liberated/tflite_runtime/README.md#build-and-test) · [Recording guide](parity-testing-guide.md#record-face-coverage)

```bash
bazel build -c opt --define MEDIAPIPE_DISABLE_GPU=1 --define OPENCV=source \
  //mediapipe/liberated:face_geometry_parity_reference \
  //mediapipe/examples/desktop/face_mesh:face_tracking_no_pipeline_run

video=parity-videos/sample-video-two-hands.avi
mkdir -p parity-videos
output_dir="$(mktemp -d parity-videos/results.pose.XXXXXX)"
assets="$PWD/bazel-bin"
face_tracker="$assets/mediapipe/examples/desktop/face_mesh/face_tracking_no_pipeline_run"
base_pb="$output_dir/base.pb"
attention_pb="$output_dir/attention.pb"
corpus="$output_dir/pose-corpus.txt"
IFS=x read -r width height < <(
  ffprobe -v error -select_streams v:0 -show_entries stream=width,height \
    -of csv=p=0:s=x "$video"
)

"$face_tracker" --input_video_path="$video" --models_root="$bundle_dir" \
  --output_data_path="$base_pb"
"$face_tracker" --input_video_path="$video" --models_root="$bundle_dir" \
  --refine_landmarks --output_data_path="$attention_pb"

metadata="$assets/mediapipe/tasks/cc/vision/face_geometry/data/geometry_pipeline_metadata_landmarks.binarypb"
taskset -c 0 "$assets/mediapipe/liberated/face_geometry_parity_reference" \
  "$assets" "$corpus" "$width" "$height" "$base_pb" "$attention_pb"
taskset -c 0 cargo run --locked --release --example face_geometry_parity -- \
  "$metadata" "$corpus" --report "$output_dir/poses.jsonl"
```

The optional report writes one JSON object per pose or fit case with both
outcomes, column-major matrices when present, numerical errors, and any parity
failure. Recorded cases use the name `recording-<input>-<frame>-<face>`, with
zero-based indices. The input order above is Base, then Attention. Keep the
corpus and metadata to compare future implementations on the same landmarks.
Use `jq -c 'select(.failure != null)' "$output_dir/poses.jsonl"` to list failures.
The comparison writes the entire report before returning a parity failure.
[Saved parity reports](parity-testing-guide.md#recorded-parity-reports)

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
