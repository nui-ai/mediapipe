# About this Branch

The `rustification` branch provides `nui-mediapipe`, a Rust library for detecting
hands and faces, estimating their landmarks, and tracking them across frames.
It also estimates head pose from face landmarks. Core's `mediapipe-rustification`
branch uses it as a Cargo dependency. [Core integration](https://github.com/nui-ai/core/tree/mediapipe-rustification)

This work builds on the C++ liberation of MediaPipe's hand tracking pipeline.
The C++ implementations and the tools used to compare them remain available as
references for the Rust implementation.

# Liberation Process Overview

The liberation work took the CPU hand tracker from MediaPipe v0.10.13 and
reproduced its behavior in a single C++ component that could run without a
MediaPipe graph. A single-calculator MediaPipe graph wrapped that same component
during the transition. The work also produced a graph-free C++ face landmark
tracker. The original per-frame comparison against the upstream graph covered
hand tracking.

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

The C++ reference revision documents the IDE setup, Bazel commands, and Python
wheel workflow. [Historical build instructions](https://github.com/nui-ai/mediapipe/blob/561c25fb9720cf70aff2ce4c942e41e84c20df61/README.md#environment-setup)

# Rustification Process Overview

The Rust work used the liberated C++ trackers as references. It moved frame
preparation, palm and face detection processing, landmark decoding and
projection, and the reuse of regions between frames into `nui-mediapipe`. The
Rust crate also computes face pose from landmarks using nalgebra. Core calls the
Rust trackers directly. The crate runs the models through the TensorFlow Lite
C API with XNNPACK as the CPU delegate. The Attention face model uses its three
existing C++ custom operators.

Three comparisons checked the port and the change to the native build.

1. **Trackers.** The initial release replay sent the same RGB frames to the
   C++ and Rust trackers. All 914 frames matched in the hand, base face, and
   Attention face runs for the compared landmarks, scores, and regions.
   [Parity testing guide](rust/mediapipe_tracking/parity-testing-guide.md) · [Initial timings](rust/mediapipe_tracking/README.md#earlier-replay-results)
2. **Face pose.** The Rust estimator and the C++ estimator received the same
   recorded landmarks. Across three recordings, 8,240 accepted poses passed
   the comparison tolerances for rotation, scale, and translation.
   [Face geometry parity](rust/mediapipe_tracking/face-geometry-parity.md)
3. **Model inference.** CMake built the pinned TensorFlow Lite and XNNPACK
   sources together with the Attention operators and their registration bridge.
   The CMake and Bazel libraries produced bit-for-bit identical outputs on the
   verifier inputs for all five models and on a captured Attention input.
   [TensorFlow Lite build and verification](mediapipe/liberated/tflite_runtime/README.md)

## Build the Rust crate

Run this command from the repository root to build the crate with its native
CPU library and staged models.

```sh
cargo build --locked --release --features bundled-runtime
```

Cargo invokes CMake and Ninja to compile `libnui_tflite.so` and prepares the
model files used by the hand and face trackers. The crate also accepts a
caller-provided library and model directory. [Native build prerequisites](mediapipe/liberated/tflite_runtime/README.md#build-and-test) · [Using `nui-mediapipe` from another crate](rust/mediapipe_tracking/README.md#use-from-another-crate)

# Limitations / Out-of-Scope

The Rust build and parity checks cover CPU inference on Linux. The earlier
liberation also focused on the CPU path because the original GPU path spans
both MediaPipe's graph framework and individual calculators.
