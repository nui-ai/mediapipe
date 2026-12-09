# Rust hand and face tracking

`nui-mediapipe` accepts borrowed RGB8 frames, including frames with
padded rows. Its hand and face trackers run detection, landmark inference, and
region reuse. `geometry::FaceGeometry::canonical()` constructs the optional pose
estimator from the canonical face metadata encoded when Cargo builds the crate.

Run `cargo build --locked --release` from the MediaPipe repository root. The
crate loads `libnui_tflite.so` at runtime and opens the models from a caller-provided
asset root. Build and stage both with the [native runtime instructions](../native/README.md).

Enable `bundled-runtime` to have Cargo build the shared library with CMake and
stage it with the hand and face models under the crate's `OUT_DIR`. This mode
uses `tflite::Runtime::linked()` and `tflite::bundled_model_root()`. An application's
build script receives the library directory as `DEP_NUI_TFLITE_LIB_DIR` and the
model root as `DEP_NUI_TFLITE_MODEL_ROOT`. Use the library directory in the
application's ELF runpath when running from the build tree. The build
script also supplies `DEP_NUI_TFLITE_SOURCE_DIR`. Core uses that path to
locate [the hand fixture](../testdata/hand.jpg) and [the face fixture](../testdata/face.png).
Both images came from the original MediaPipe test data.

The hand tracker runs a 192×192 palm detector when it needs more regions.
It runs a 224×224 landmark model on each tracked or detected crop and returns
21 viewport landmarks, 21 object landmarks, and scores for hand presence and
handedness. Accepted landmarks supply tracking regions for the next frame.

`FrameResult::palm_detection_ran` distinguishes a skipped detector pass from
one that ran and returned no palms. `palm_detections` lists the confidences,
keypoints, and rectangles of the returned palms. For each accepted hand,
`Hand::landmark_input_source` identifies which detection or previous-frame
hand supplied the crop. `landmark_input_rect` is the region sampled for this
frame, and `rect_from_landmarks` is the candidate computed for the next frame.

The [face tracker walkthrough](face-tracking.md) describes the
parallel face pipeline and its face presence gate.

## Use from another crate

Point the dependency at a checkout while developing locally.

```toml
[dependencies]
nui-mediapipe = { path = "../mediapipe" }
```

For a Git dependency, set `git` to `ssh://git@github.com/nui-ai/mediapipe.git` and
`rev` to a commit containing the crate. Provide the native bundle built from
that same revision with the application.

```rust
use std::path::Path;

use nui_mediapipe::{hand, preprocess::RgbImage, tflite::Runtime};

fn open_hands(bundle: &Path) -> Result<hand::Tracker, String> {
    // The bundle must contain a trusted build of the runtime.
    let runtime = unsafe { Runtime::load(&bundle.join("lib/libnui_tflite.so"))? };
    hand::Tracker::new(&runtime, bundle, 2)
}

fn track_frame(
    tracker: &mut hand::Tracker,
    rgb: &[u8],
    width: usize,
    height: usize,
    stride: usize,
) -> Result<hand::FrameResult, String> {
    tracker.process(&RgbImage::new(rgb, width, height, stride)?)
}
```

### Detect palms in a single frame

With `bundled-runtime`, open the palm detector once and reuse it for each
decoded RGB8 frame. Supply the source dimensions and row stride through
`RgbImage`. The detector prepares its tensor and returns `PalmDetection`
boxes and keypoints in source-image coordinates.

```rust
use std::num::NonZeroUsize;

use nui_mediapipe::{hand::{PalmDetection, PalmDetector}, preprocess::RgbImage};

fn detect_palms(frames: &[RgbImage<'_>]) -> Result<Vec<Vec<PalmDetection>>, String> {
    let mut detector = PalmDetector::new()?;
    frames.iter()
        .map(|frame| detector.detect(frame, 0.5, NonZeroUsize::MIN))
        .collect()
}
```

Each detection's `expanded` rectangle is a candidate for landmark inference.
The tracker can discard that candidate during overlap filtering. For a custom installation, use
`PalmDetector::with_runtime` with its loaded runtime and model asset root.

## Tracker test recordings

The [recording guide](recording-test-clips.md) gives separate face and hand
coverage checklists. The [repository README](../README.md#rustification-process-overview)
identifies the historical revision with the C++–Rust comparison tools.

### Earlier replay results

In the initial release replay with the Bazel-built TFLite runtime, all 914 frames
matched for counts and detector decisions. Every compared landmark, score, and
rectangle matched exactly.

| Mode | Paired results | C++ median | Rust median |
| --- | ---: | ---: | ---: |
| Hands, maximum 3 | 1,853 | 34.64 ms | 34.25 ms |
| Base face | 856 | 2.26 ms | 2.42 ms |
| Attention face | 857 | 3.13 ms | 3.20 ms |

The C++ reference's hand C ABI copied the last surviving palm's score and
pre-expansion rectangles into each diagnostic record. The replay accounted
for that layout. The Rust tracker keeps those values for each individual palm.
