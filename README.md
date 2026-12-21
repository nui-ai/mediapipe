# Rust hand and face tracking

`nui-mediapipe` is a Rust library for detecting hands and faces, estimating
their landmarks, and tracking them across frames. It also estimates head pose
from face landmarks. Core uses it as a Cargo dependency on its
`mediapipe-rustification` branch. [Core integration](https://github.com/nui-ai/core/tree/mediapipe-rustification)

The crate runs the models on the CPU with TensorFlow Lite and XNNPACK. The
bundled build uses CMake and Ninja to build `libnui_tflite.so`. This checkout
contains the C++ bridge and the three custom operators used by the Attention
face model.

## Liberation process

MediaPipe v0.10.13 provided the CPU hand-tracking baseline, which had already
been tested for consistent behavior and performance in Core's use cases. The
liberation work reproduced its behavior in a single C++ component that could
run without a MediaPipe graph. A single-calculator MediaPipe graph wrapped that
same component during the transition. The work also produced a graph-free C++
face landmark tracker. The original per-frame comparison against the upstream
graph covered hand tracking.

After each reduction, verification programs compared results from the same
video frame by frame.

- A C++ program compared the reduced pipeline's output with output recorded from
  the original v0.10.13 graph. The `buildable-reference` branch contains the
  executable that records the original output for a supplied video. [Original pipeline reference](https://github.com/nui-ai/mediapipe/tree/buildable-reference)
- A Python program performed the same comparison.
- A C++ program exercised the new C API around the liberated component.
- A Rust program called the C++ component through Rust bindings to that C API.

The comparisons made it possible to check each change before proceeding to the
next one. The hand-tracking model inference stayed the same and continued to
dominate the time per frame. The C++ component continued to propagate errors
through Abseil status values. The comparison tools can also report differences
when exact equality is too strict for the change being evaluated.

The C++ reference revision contains the graph sources and documents the IDE
setup, Bazel commands, and Python wheel workflow.
[Historical build instructions](https://github.com/nui-ai/mediapipe/blob/561c25fb9720cf70aff2ce4c942e41e84c20df61/README.md#environment-setup)

## Rustification process overview

The Rust work used the liberated C++ trackers as references. It moved frame
preparation, palm and face detection processing, landmark decoding and
projection, and the reuse of regions between frames into `nui-mediapipe`. The
Rust crate also computes face pose from landmarks using nalgebra. Core calls the
Rust trackers directly. The crate runs the models through the TensorFlow Lite
C API with XNNPACK as the CPU delegate. The Attention face model uses its three
existing C++ custom operators.

Three comparisons checked the port and the switch from Bazel to CMake for TensorFlow Lite.

1. **Trackers.** The initial release replay sent the same RGB frames to the
   C++ and Rust trackers. All 914 frames matched in the hand, base face, and
   Attention face runs for the compared landmarks, scores, and regions.
   The later 4,288-frame Gesture Studio clip matched in both face modes.
   [Initial timings](docs/usage.md#earlier-replay-results)
2. **Face pose.** The Rust estimator and the C++ estimator received the same
   recorded landmarks. Across three recordings, 8,240 accepted poses passed
   the comparison tolerances for rotation, scale, and translation.
   On the later Gesture Studio clip, 6,928 of 6,929 pose comparisons passed.
   Attention frame 4173 differed by 0.01119° against the 0.01° rotation
   tolerance.
3. **Model inference.** CMake built the pinned TensorFlow Lite and XNNPACK
   sources together with the Attention operators and their registration bridge.
   The CMake and Bazel libraries produced bit-for-bit identical outputs on the
   verifier inputs for all five models and on a captured Attention input.
   [TensorFlow Lite build and verification](tflite-runtime/README.md)

Commit `fd4ea5ff3630a1bbbe9b92e44d115f018ff24490` is the last revision with
the C++–Rust parity executables, the replay guide, and the report index. Read
the archived guide from this checkout with:

```sh
git show fd4ea5ff3:rust/mediapipe_tracking/parity-testing-guide.md
```

The original parity recordings and reports are local files under the ignored
`parity-videos/` directory. The [recording guide](docs/recording-test-clips.md)
describes how to capture new inputs for tracker testing.

## Build the Rust crate

Run this command from the repository root to build the crate with the
TensorFlow Lite shared library and staged models.

```sh
cargo build --locked --release --features bundled-runtime
```

Cargo invokes CMake and Ninja to compile `libnui_tflite.so` and prepares the
model files used by the hand and face trackers. The crate also accepts a
caller-provided library and model directory. [TensorFlow Lite build prerequisites](tflite-runtime/README.md#building-and-testing) · [Using `nui-mediapipe` from another crate](docs/usage.md#use-from-another-crate)

A clean build fetches the pinned TensorFlow Lite and XNNPACK sources and their
dependencies. All five model files come from the checkout. The [archive of build inputs](tflite-runtime/README.md#the-cc-source-dependencies-archive)
preserves those inputs and shows how to rebuild offline if the upstream files
become unavailable.

## Tracking and geometry

- [Hand landmark crops across frames](docs/hand-landmark-crops.md)
- [Hand landmark model architecture](docs/hand-landmark-model.md)
- [Face detection, landmark inference, and region reuse](docs/face-tracking.md)
- [Face landmark coordinates and pose](docs/face-landmark-geometry.md)
- [Runtime licenses and redistribution](tflite-runtime/LICENSES.md)
