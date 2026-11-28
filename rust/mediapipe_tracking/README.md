# Rust hand and face tracking

`nui-mediapipe` accepts borrowed RGB8 frames, including frames with
padded rows. Its hand and face trackers run detection, landmark inference, and
region reuse. `geometry::FaceGeometry::canonical()` constructs the optional pose
estimator from the canonical face metadata encoded when Cargo builds the crate.

Run `cargo build --locked --release` from the MediaPipe repository root. The
crate loads `libnui_tflite.so` at runtime and opens the models from a caller-provided
asset root. Build and stage both with the [native runtime instructions](../../mediapipe/liberated/tflite_runtime/README.md).

Enable `bundled-runtime` to have Cargo build the shared library with CMake and
stage it with the hand and face models under the crate's `OUT_DIR`. This mode
uses `tflite::Runtime::linked()` and `tflite::bundled_model_root()`. An application's
build script receives the library directory as `DEP_NUI_TFLITE_LIB_DIR` and the
model root as `DEP_NUI_TFLITE_MODEL_ROOT`. Use the library directory in the
application's ELF runpath when running from the build tree.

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

## Replay the liberation recording

The `sequence_parity` example compares the Rust trackers with the C++ reference
trackers on each frame of `sample-video-two-hands.avi`. Set `bundle_dir` to the
staged native bundle and `reference` to the absolute path of the reference
tracker's shared library. For `face-base` and `face-attention`, use
`libface_tracking_c_api.so` and a maximum of `1`.

```sh
ffmpeg -loglevel error -i sample-video-two-hands.avi -pix_fmt rgb24 -f rawvideo - |
  cargo run --locked --release --example sequence_parity -- hand "$reference" \
  "$bundle_dir/lib/libnui_tflite.so" "$bundle_dir" 1280 720 3
```

The [face geometry parity example](face-geometry-parity.md) compares pose output
from recorded landmarks. The `attention_parity` example compares an Attention
tensor with the output tensors captured by the C++ reference.

In the initial release replay with the Bazel-built TFLite runtime, all 914 frames
matched for counts and detector decisions. Every compared landmark, score, and
rectangle matched exactly.

| Mode | Paired results | C++ median | Rust median |
| --- | ---: | ---: | ---: |
| Hands, maximum 3 | 1,853 | 34.64 ms | 34.25 ms |
| Base face | 856 | 2.26 ms | 2.42 ms |
| Attention face | 857 | 3.13 ms | 3.20 ms |

The hand C ABI refers to the last surviving palm in each diagnostic record.
The replay accounts for that layout when comparing the Rust tracker, which keeps
each palm's own score and rectangles.
