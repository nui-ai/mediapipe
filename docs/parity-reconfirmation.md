# 3D hand landmark parity with MediaPipe 0.10.13

On the December 24, 2026 recording, the Rust tracker reproduced the 3D hand
landmark predictions of Google’s original MediaPipe 0.10.13 CPU pipeline exactly.
Both agreed on hand presence across all 1,220 frames. Every X, Y, and Z
coordinate matched bit for bit on the 1,196 frames with a hand.

The comparisons cover both stages of the port in this repository, from the
MediaPipe graph (`503e31e57`) to standalone C++ (`561c25fb9`) and then to
Rust (`1ec72016a`). Core supplied the recording from a checkout based on
commit `56a45cbc2`.

## Table of contents

- [Recording and comparison method](#recording-and-comparison-method)
- [Parity with the pre-Rust C++ tracker](#parity-with-the-pre-rust-c-tracker)
- [Parity with the original Google MediaPipe graph](#parity-with-the-original-google-mediapipe-graph)
- [Reproducing the predictions saved in the export](#reproducing-the-predictions-saved-in-the-export)

## Recording and comparison method

Core’s image and inference stream viewer and recorder exported
`1798185144896600061` from `recording-set-2026-12-24-143615-190272`. It contains
1,220 JPEG images at 1280 × 720.

Local changes to Core’s exporter added episode ranges in `episodes.json`.
This metadata had no effect on the input images or the parity results. The
camera sequence numbers alone identify the same three episode starts
(frames 1, 372, and 821), so both methods give the same tracking resets.

For each comparison, both trackers received the same decoded RGB pixels in
capture order. Each tracker started each episode with palm detection, then
used its own previous landmarks to locate the hand in subsequent frames.
Both tracked up to one hand and used the full palm detection and hand landmark
models with confidence thresholds of 0.5.

The comparison checked hand presence on every frame. When both trackers
returned a hand, it paired the 21 landmarks by index and compared their X, Y,
and Z coordinates in meters. These are the hand-relative 3D coordinates that
MediaPipe calls `WORLD_LANDMARKS` and Rust calls `object_landmarks`.
[Hand landmark model outputs](hand-landmark-model.md#model-inputs-and-outputs)

## Parity with the pre-Rust C++ tracker

Commit `561c25fb9` is the immediate parent of `99e4cfbd5`, which introduced
the Rust tracker. At that point, the C++ tracker already ran without the
MediaPipe graph. Both model files were byte-for-byte identical to those at
Rust commit `1ec72016a`.

With FFmpeg decoding the JPEGs, C++ and Rust both returned a hand on **1,197
frames**. Neither returned a hand on frames 1–23. All **25,137 paired 3D
landmarks** matched exactly. The maximum distance between corresponding
points was **0 mm**.

## Parity with the original Google MediaPipe graph

The upstream reference was Google’s April 2024 MediaPipe 0.10.13 release
commit `503e31e57`. The comparison also covered `304ce609a`, a commit in
this fork before the team began replacing the graph with standalone C++.
The two commits have byte-for-byte identical `HandLandmarkTrackingCpu` graph
definitions. Both model files matched the SHA-256 hashes pinned by the release.

The release build used the fork’s newer TensorFlow Lite dependencies and a
compatibility patch for operator registration. The hand graph and its
calculators were unchanged.

Both graph builds and Rust used the viewer’s `zune-jpeg` decoder settings.
All three returned a hand on **1,196 frames** and no hand on frames 1–23
and 623. All **25,116 paired 3D landmarks** matched bit for bit across
**75,348 coordinates**.

| Episode | Frames (one-based, inclusive) | Frames with a hand | Exact 3D landmark matches |
| --- | --- | ---: | ---: |
| 1 | 1–371 | 348 | 7,308 |
| 2 | 372–820 | 448 | 9,408 |
| 3 | 821–1,220 | 400 | 8,400 |
| **Total** | **1–1,220** | **1,196** | **25,116** |

Frame 623 accounts for the one-frame difference between the two comparisons.
Rust returned a hand on that frame with FFmpeg and no hand with `zune-jpeg`.
Each reference agreed with Rust when it received the same pixels.

## Reproducing the predictions saved in the export

The export also contains hand crops and viewer predictions. Live tracking
can begin before recording starts, so the first saved image may already have
a crop derived from an earlier frame. Starting palm detection on that image
can produce a different crop and change the subsequent tracking path.

To test this, the Rust tracker used the viewer’s JPEG decoder and the first
saved crop of each episode, then chose every subsequent crop on its own.
The first two episodes reproduced every saved hand exactly. In the third,
the first frame’s 3D landmarks matched, but tracking diverged on frame 822.

Decreasing the starting crop’s normalized X center on frame 821 by one
`f32` step reproduced all 400 frames of that episode exactly. Both center
values map to the same pixel center and round back to the same saved value.
The tracker uses the original normalized center to project landmarks and
derive the next crop, so the two values can lead to different tracking paths.
[Landmark projection and crop geometry](../src/hand.rs#L383)

With that adjustment, Rust reproduced **all 1,190 saved hands exactly**.
It also returned a hand on 29 frames where the export contained a crop
without a prediction. The export does not record the reason for those
omissions.
