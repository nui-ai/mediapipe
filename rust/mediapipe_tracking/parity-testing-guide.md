# Parity testing guide

This guide tests the Rust port of the liberated C++ hand and face tracking
stack against the C++ implementation it was ported from. Both trackers receive
the same ordered RGB frames decoded from an AVI and use the same staged model
files. Each replay keeps tracker state across frames and writes both outputs to
a per-frame JSON Lines report. The face pose comparison feeds the same saved
landmarks to the Rust and C++ pose estimators.

## Capture and save an AVI

- Record at the camera resolution, framing, and distances you normally use.
  Leave room in the frame to move near and far, and keep the lighting steady
  for the first coverage take.
- In Gesture Studio, use direct camera capture with
  `NUI_IMAGE_INFERENCE_PUBLISHER_MODE=0` and `--allow-cameras`. The
  `--no-video-recording` option disables AVI output. After ending the take,
  copy the segment's `video/video.avi` into the repository's gitignored
  `parity-videos/` directory under a descriptive name.
- Note the camera settings, rough segment times, and what you changed in each
  segment. If you need capture timestamps, copy Gesture Studio's
  `frame-times.json` alongside the AVI as `<clip-name>.frame-times.json`. The
  AVI is encoded at a fixed frame rate, so its playback times can differ
  from the capture times.

Verify the decoded frame count and record the input checksum. Replace the
filename with your clip.

```bash
video=parity-videos/sample-video-two-hands.avi
ffprobe -v error -select_streams v:0 -count_frames \
  -show_entries stream=width,height,avg_frame_rate,nb_read_frames "$video"
sha256sum "$video"
```

## Set up the replay

Run the following commands in Bash from the repository root. Build and stage
the native runtime and models, then set `bundle_dir` to that staged directory.
Bazel builds the C++ reference libraries used by the comparison.
[Native bundle instructions](../../mediapipe/liberated/tflite_runtime/README.md#build-and-test)

```bash
bazel build -c opt --define MEDIAPIPE_DISABLE_GPU=1 --define OPENCV=source \
  //mediapipe/examples/desktop/hand_tracking:libhand_tracking_c_api.so \
  //mediapipe/examples/desktop/face_mesh:libface_tracking_c_api.so

bundle_dir=/tmp/nui-tflite-bundle
assets="$PWD/bazel-bin/mediapipe/examples/desktop"
mkdir -p parity-videos
reports="$(mktemp -d parity-videos/results.XXXXXX)"

replay_tracking() (
  set -euo pipefail
  mode=$1
  video=$2
  reference=$3
  max_objects=$4
  shift 4
  IFS=x read -r width height < <(
    ffprobe -v error -select_streams v:0 -show_entries stream=width,height \
      -of csv=p=0:s=x "$video"
  )

  ffmpeg -nostdin -loglevel error -i "$video" -map 0:v:0 -fps_mode passthrough \
    -pix_fmt rgb24 -f rawvideo - |
    cargo run --locked --release --example sequence_parity -- "$mode" "$reference" \
      "$bundle_dir/lib/libnui_tflite.so" "$bundle_dir" "$width" "$height" "$max_objects" \
      --report "$reports/$mode.frames.jsonl" "$@"
)
printf 'Reports directory: %s\n' "$reports"
```

## Face

### Record face coverage

Start with one continuous take of about 60–90 seconds. Keep distances within
the application's operating range.

1. At near, usual, and far distances, hold a neutral frontal pose, turn left
   and right, look up and down, and tilt toward each shoulder.
2. At the usual distance, hold your head still for several blinks, one-eye
   closures, gaze changes, a smile, pursed lips, an open mouth, and a short
   spoken phrase. Repeat a few expressions while turning your head.
3. Move from near to far and back. Leave the frame briefly and re-enter to
   exercise redetection after tracking is lost.

### Replay face tracking and pose

Replay the same clip once per mode. Use a maximum of one face for the
single-person recording above.

```bash
video=parity-videos/gesture-studio-face-coverage-2026-12-01.avi
reference="$assets/face_mesh/libface_tracking_c_api.so"
replay_tracking face-base "$video" "$reference" 1
replay_tracking face-attention "$video" "$reference" 1
```

To compare pose, set `video` in the face geometry commands to the same AVI.
The commands generate both sets of reference landmarks and run
`face_geometry_parity` once on the resulting corpus. It reports rotation,
relative scale, and translation deltas for each face.
[Face geometry replay commands and tolerances](face-geometry-parity.md#run-the-comparison)

The example face clip has a known borderline pose failure on Attention frame
4173, where the rotation delta was 0.01119° against the 0.01° tolerance.

## Hands

### Record hand coverage

Start with one continuous take of about 60–90 seconds. Keep both hands within
the normal working volume for the camera.

1. Show your left and right hand separately, then show both together. Pause
   with each hand alone and with both hands so the replay covers handedness
   and changes in the number of tracked hands.
2. At near, usual, and far distances, show palm and back of hand, rotate and
   tilt the wrist, open and close the hand, point, pinch, and spread the
   fingers. Hold some poses and move between others at normal gesture speed.
3. Cross or briefly overlap the hands, then separate them. Let one hand leave
   and re-enter while the other remains in view. Finish by taking both out of
   frame and bringing them back to exercise palm detection again.

### Replay hand tracking

The liberation replay used a maximum of three hands. For a new fixture, use
the maximum configured by the application you are testing.

```bash
video=parity-videos/sample-video-two-hands.avi
reference="$assets/hand_tracking/libhand_tracking_c_api.so"
replay_tracking hand "$video" "$reference" 3
```

The original 914-frame liberation clip has SHA-256
`140455a9ae4531241e688b2a1e5508429a64bb670a7442d20c8d1cbc1500fcc0`.

## Recorded parity reports

The links below point to reports saved locally under the gitignored
`parity-videos/reports/` directory. Use the replay commands above to generate
reports in another checkout with the same recordings.

- **Liberation clip, 914 frames.** All frames matched in all three tracking
  modes, with 1,853 hand results, 856 Base faces, and 857 Attention faces.
  All 1,713 recorded face poses passed.
  [Hands](../../parity-videos/reports/liberation-914/hand.frames.jsonl) ·
  [Base](../../parity-videos/reports/liberation-914/face-base.frames.jsonl) ·
  [Attention](../../parity-videos/reports/liberation-914/face-attention.frames.jsonl) ·
  [Pose](../../parity-videos/reports/liberation-914/poses.jsonl)
- **Gesture Studio smoke clip, 132 frames.** Base and Attention each matched
  on all 132 faces. All 264 recorded face poses passed.
  [Base](../../parity-videos/reports/gesture-studio-smoke-2026-12-01/face-base.frames.jsonl) ·
  [Attention](../../parity-videos/reports/gesture-studio-smoke-2026-12-01/face-attention.frames.jsonl) ·
  [Pose](../../parity-videos/reports/gesture-studio-smoke-2026-12-01/poses.jsonl)
- **Gesture Studio face coverage clip, 4,288 frames.** All frames matched in
  both tracking modes, with 3,503 Base faces and 3,426 Attention faces. Pose
  passed on 6,928 of 6,929 comparisons. Attention frame 4173 was the one case
  outside tolerance.
  [Base](../../parity-videos/reports/gesture-studio-face-coverage-2026-12-01/face-base.frames.jsonl) ·
  [Attention](../../parity-videos/reports/gesture-studio-face-coverage-2026-12-01/face-attention.frames.jsonl) ·
  [Pose](../../parity-videos/reports/gesture-studio-face-coverage-2026-12-01/poses.jsonl)

The face coverage clip has SHA-256
`c374d11753a06237a0bd7b89b15feea7fd7572ee6012315c9499aea6ef5dafa7`.

## Read and reproduce the results

- Each report has one record per decoded frame with a zero-based
  `frame_index`, the `reference` and `candidate` outputs, and `differences`
  with counts and maximum absolute deltas. Compare the total frame count in
  the summary with the count from `ffprobe`. Outputs follow each tracker's
  returned order and objects are compared by index when counts match.
  Non-finite floats appear as `null`.
- The replay finishes the clip before returning a parity failure for changes
  in object counts, detector decisions, handedness, or landmark counts, or
  for non-finite paired values. Numeric deltas between finite values appear
  in the report and summary. Pass `--report-only` as the last argument to
  `replay_tracking` when an experiment should exit successfully despite
  parity failures. Input, tracker, and report I/O errors still fail the run.
- Use a new `reports` directory for another run. Keep the input checksum, mode,
  object limit, model hashes, and the revisions or hashes of the binaries
  and libraries with the results. Keep the AVI and full reports in local
  storage.

List only the frames that differ, including frames with finite numerical
deltas. Change the report name for the mode you ran.

```bash
jq -c 'select(.different) | {frame_index, differences}' "$reports/face-attention.frames.jsonl"
```
