# C/C++ build Requirement Options Going Forward

This crate runs hand and face inference with a TensorFlow Lite runtime built
from an aging September 2024 snapshot. This note compares three ways to
replace that runtime and, independently, avoid a C/C++ build altogether for
inference. It covers the five models used by Core and Desktop Agent, the
implications of keeping or replacing the legacy Attention face model, and
the evidence needed to judge a change in downstream head tracking.

## Table of contents

- [The two goals](#the-two-goals)
- [TensorFlow and TensorFlow Lite in this codebase](#tensorflow-and-tensorflow-lite-in-this-codebase)
- [Why the runtime is pinned](#why-the-runtime-is-pinned)
- [Three paths forward](#three-paths-forward)
- [What Face Mesh V2 changes](#what-face-mesh-v2-changes)
  - [The MediaPipe APIs and the V2 model](#the-mediapipe-apis-and-the-v2-model)
  - [First detection, ongoing tracking, and reacquisition](#first-detection-ongoing-tracking-and-reacquisition)
  - [What the model cards measured](#what-the-model-cards-measured)
  - [What a standalone swap could improve](#what-a-standalone-swap-could-improve)
- [Licensing and developer API implications](#licensing-and-developer-api-implications)
- [Verification and acceptance criteria](#verification-and-acceptance-criteria)
- [Current known C/C++ build issue](#current-known-cc-build-issue)

## The two goals

1. **Replace the aging TensorFlow Lite runtime.** The bundled interpreter
   reports `2.18.0` and comes from a snapshot about 26 months old as of
   December 2026. The Attention bridge relies on that generation's
   experimental custom-operator API and C++ internals. Qualify a maintained
   inference runtime that supports the tracking models and the interfaces
   needed to run them. [Current pin](../tflite-runtime/CMakeLists.txt) · [Attention bridge](../tflite-runtime/tflite_bridge.cc)
2. **Avoid a C/C++ build altogether.** Use a runtime that its maintainers have
   already compiled for each target we ship. Our release build and downstream
   builds package the shared library and model files. Cargo compiles the Rust
   tracker, which calls the library locally at runtime.

Publishing our own prebuilt `libnui_tflite.so` could save Core and Desktop Agent
from compiling it. Producing that library in release CI would still require
our C/C++ build. A prebuilt library from the runtime maintainers can remove
that build from both places. The scope here is the inference runtime and its
operators. [Current build and bundle layout](../tflite-runtime/README.md#building-and-testing)

## TensorFlow and TensorFlow Lite in this codebase

TensorFlow is the broader framework used to develop and train models.
TensorFlow Lite is its on-device inference runtime and uses a FlatBuffer
model format. This crate starts with five ready-to-run `.tflite` files. The
build copies the two hand models and three face models from the checkout. Rust
prepares input tensors, calls the TensorFlow Lite interpreter through its
`TfLite*` C API, and uses the outputs for detection and tracking. The crate
does no TensorFlow training or model conversion at build time or runtime.
[Model staging](../tflite-runtime/stage_models.cmake) · [Rust inference calls](../src/tflite.rs) · [TensorFlow model conversion](https://developers.google.com/edge/litert/conversion/tensorflow/overview)

CMake fetches the full TensorFlow source archive because the pinned revision
includes the interpreter in `tensorflow/lite`. It builds the Lite C target
into `libnui_tflite.so` with XNNPACK and the MediaPipe Attention kernels.
The installed library does inference without the full TensorFlow runtime
or Python. The reported `2.18.0` comes from the TensorFlow source tree's
version macros. Attention needs three MediaPipe operators implemented against
Lite interfaces, which is the main reason the C++ bridge is coupled to
this source tree. [CMake targets](../tflite-runtime/CMakeLists.txt) · [Lite version header](https://github.com/tensorflow/tensorflow/blob/5329ec8dd396487982ef3e743f98c0195af39a6b/tensorflow/lite/version.h)

Google now develops LiteRT in a separate repository. LiteRT still supports
the `.tflite` format and offers the Interpreter API alongside the newer
`CompiledModel` API. A runtime upgrade can reuse existing model files if the
candidate supports their operator names and versions and the Rust integration
can use its interfaces. Attention's custom registrations need particular
verification. The TensorFlow and LiteRT release numbers track separate
projects. [TensorFlow 2.20 release notes](https://github.com/tensorflow/tensorflow/releases/tag/v2.20.0) · [LiteRT runtime APIs](https://developers.google.com/edge/litert/overview)

## Why the runtime is pinned

The current runtime uses TensorFlow commit `5329ec8dd396487982ef3e743f98c0195af39a6b`
from September 24, 2024 and reports version `2.18.0`. MediaPipe moved to a
newer TensorFlow snapshot in July 2025 as part of a Bazel, Protobuf, and
dependency update. A subsequent revert restored the dependency set together.
The Rust port picked up the restored revision from its C++ reference build.
[Original pin](https://github.com/nui-ai/mediapipe/commit/c67c7f716455fc91c04ab597d5f90521fde5976c) · [2025 update](https://github.com/nui-ai/mediapipe/commit/eeba03e92dac6cbec0c1d0b21e8245c987c3744b) · [Revert](https://github.com/nui-ai/mediapipe/commit/60160eab04d5f72698cf4a216b6b62d9a815fcc1)

CMake carried over the reference build's April 2025 XNNPACK revision
`5ff876e4`, along with its `cpuinfo` and `pthreadpool` revisions. XNNPACK runs
optimized CPU kernels. TensorFlow Lite selects the parts of the graph to hand
to XNNPACK, and CPU feature detection and threading affect which kernels run
and how they are scheduled. The repo records bit-for-bit agreement between the
Bazel and CMake builds on the verifier inputs for all five models and one
captured Attention crop. [Dependency pins](../tflite-runtime/CMakeLists.txt) · [Historical runtime comparison](https://github.com/nui-ai/mediapipe/blob/fd4ea5ff3630a1bbbe9b92e44d115f018ff24490/mediapipe/liberated/tflite_runtime/README.md#compare-with-a-reference)

The palm detector, hand landmark model, face detector, and Base face landmark
model use built-in TensorFlow Lite operators. Legacy Attention uses three
additional operators, all at version 2. A CPU kernel implements each operator
when the interpreter reaches it in the model graph.

| Attention operator | Nodes | What the kernel does |
| --- | ---: | --- |
| `Landmarks2TransformMatrix` | 3 | Computes a crop transform from predicted landmarks. |
| `TransformTensorBilinear` | 3 | Resamples feature tensors for the refinement branches. |
| `TransformLandmarks` | 5 | Maps the refined points back through the transform. |

The current C++ bridge registers those kernels before the interpreter opens
Attention. The kernels use TensorFlow Lite's C++ internals and attribute
helpers added by the repository's patch. The bridge creates the XNNPACK
delegate with the same runtime headers. Rust's loader resolves the bridge's
symbols for every caller and reports the TensorFlow Lite version as provenance.
The exact revision is supported by the historical comparison. An upgrade has
to meet the operator, interface, and behavior requirements of the bundle.
[Registration bridge](../tflite-runtime/tflite_bridge.cc) · [TensorFlow patch](../third_party/org_tensorflow_custom_ops.diff) · [Rust loader](../src/tflite.rs)

## Three paths forward

| Path | How it moves off the old revision | What we compile | Tracking model |
| --- | --- | --- | --- |
| **1. Upgrade the patched bundle** | Qualify a newer TensorFlow Lite release and a compatible CPU delegate stack. | The TensorFlow Lite runtime, bridge, and Attention kernels still require our C/C++ build. | Keep all five model files. |
| **2. Use a prebuilt runtime with our own Attention kernels** | Qualify a prebuilt release with a version-aware custom operator interface. | Cargo can compile the ported kernels as Rust. Keeping the kernels in C++ would require compiling a smaller C++ library. | Keep all five model files. |
| **3. Use standalone Face Mesh V2** | Qualify a prebuilt runtime for the four existing built-in-only models and V2. | Cargo compiles the Rust tracker. We package the prebuilt runtime and model assets, which removes the C/C++ build for inference. | Change the face landmark model while keeping the existing detector and tracker. |

**Path 1** starts with the current patch and bridge. A newer source build
provides a narrow experiment because the model files and Rust interface stay
the same. The CMake build and dependency notices follow the new runtime
release. [TensorFlow 2.22.0 release](https://github.com/tensorflow/tensorflow/releases/tag/v2.22.0) · [Runtime packaging notices](../tflite-runtime/LICENSES.md)

**Path 2** moves the attribute parsing and kernel math out of the TensorFlow
tree. With a Rust port, the tracker registers C-compatible Rust callbacks using
the prebuilt runtime's exported interface. The callbacks read input tensors,
prepare output shapes, and implement the original math. The runtime must
resolve each operator by name at version 2. The Rust implementation must also
match boundary behavior, including the bilinear sampler's half-pixel correction
and handling of samples outside the feature map.
[Operator callback interface](https://github.com/google-ai-edge/LiteRT/blob/main/tflite/core/c/operator.h) · [Existing bilinear kernel](../tflite-runtime/attention_ops/transform_tensor_bilinear.cc)

**Path 3** runs Face Mesh V2, Google's newer model for estimating a 478-point
face mesh from a crop, in the existing Rust face tracker. Rust already decides
when to call the face detector, chooses the next crop, and projects landmarks
into the original frame.
[Model and pipeline changes](#what-face-mesh-v2-changes)

## What Face Mesh V2 changes

### The MediaPipe APIs and the V2 model

The **legacy MediaPipe Solutions API** gave applications ready-to-use features
such as Face Mesh. In Python, `mp.solutions.face_mesh.FaceMesh` accepted a full
RGB frame and ran the detector, crop preparation, landmark inference, and
tracking graph. Its `refine_landmarks` option selected the Attention model.
The Rust port implements the relevant graph behavior and calls the models
directly through TensorFlow Lite. [Legacy Face Mesh documentation](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/face_mesh.md) · [Rust face tracker](face-tracking.md)

The **MediaPipe Tasks API** is the newer set of interfaces that Google ships
in the MediaPipe Tasks SDK. Its successor to Face Mesh is the `FaceLandmarker`
task, available in Python as `mp.tasks.vision.FaceLandmarker`. An application
passes images or video frames to the SDK, which runs the full pipeline and
returns landmarks and, when requested, expression scores or a face transform.
Google calls these application-facing features MediaPipe Solutions and uses
the phrase **MediaPipe Solution APIs** in its terms for their use.
[Tasks SDK overview](https://developers.google.com/edge/mediapipe/solutions) · [Face Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) · [MediaPipe API terms](https://developers.google.com/edge/mediapipe/legal/tos)

**Face Mesh V2** is the neural network that the Face Landmarker task uses to
estimate a 478-point mesh from a cropped face. Google ships the network as
`face_landmarks_detector.tflite` inside `face_landmarker.task`, the model
bundle loaded by the Tasks API. The bundle also contains BlazeFace, a
short-range detector that locates faces in the full frame, plus an expression
model and face geometry metadata.
[Face Landmarker bundle contents](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker)

The model card dates the network to September 2022. MediaPipe `v0.9.3.0`
added support for Face Mesh V2 in the landmark graph and introduced the
Face Landmarker task APIs in April 2023. Google announced Face Landmarker
as part of the MediaPipe Solutions preview at I/O in May 2023.
[V2 model card, p. 1](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf#page=1) · [MediaPipe v0.9.3.0 release notes](https://github.com/google-ai-edge/mediapipe/releases/tag/v0.9.3.0) · [Google I/O announcement](https://developers.googleblog.com/en/introducing-mediapipe-solutions-for-on-device-machine-learning/)

The bundled BlazeFace graph and weights match the detector pinned by this
repository. Decoding both files with the TensorFlow Lite schema found a
difference only in the embedded metadata.
[Face Landmarker bundle contents](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker) · [Rust detector pin](../tflite-runtime/stage_models.cmake)

Path 3 would take just the V2 landmark network from the bundle and call it
through the inference runtime. Attention takes a 192 by 192 face crop and
returns a mesh plus separate lip, eye, and iris tensors that Rust merges into
478 points. V2 takes a 256 by 256 RGB crop with values in `[0, 1]` and returns
478 XYZ triples directly, along with a face presence logit and a tongue-out
score. The Rust adapter would sample the selected region at 256 by 256,
normalize the triples by that input size, and apply sigmoid to the presence
logit. The pose solver can consume the resulting 478 points and uses the
first 468 for its fit.
[V2 input and output tensors](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker#sub-model-face_landmarks_detectortflite) · [Decoding in the Tasks graph](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/cc/vision/face_landmarker/face_landmarks_detector_graph.cc) · [Rust pose semantics](face-landmark-geometry.md)

### First detection, ongoing tracking, and reacquisition

Both the legacy Face Mesh graph and the newer Face Landmarker graph use the
same basic loop in video. A detector finds a candidate face, a landmark model
estimates its mesh from a crop, and the accepted landmarks determine where
to crop the next frame. The Rust tracker follows that loop. The Tasks graph
has its own region association, supports temporal smoothing in single-face
video or live-stream mode, and runs detection for each independent image.
[Legacy graph](https://github.com/nui-ai/mediapipe/blob/fd4ea5ff3630a1bbbe9b92e44d115f018ff24490/mediapipe/modules/face_landmark/face_landmark_front_cpu.pbtxt) · [Tasks graph](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/cc/vision/face_landmarker/face_landmarker_graph.cc)

1. **First detection.** With no face region from the previous frame, BlazeFace
   searches a 128 by 128 view of the full image. The Rust tracker uses its
   bounding box for the crop's center and size, and two eye keypoints to
   orient the crop. It samples the pixels from the original frame and passes
   them to the landmark model. If BlazeFace returns zero candidates, that
   frame ends before landmark inference.
2. **Ongoing tracking.** The Rust tracker can skip BlazeFace when it has
   enough regions from the last frame. It uses the previous mesh's face
   outline and outer eye corners to place and orient each crop on the current
   frame. With modest motion between frames, this tends to center the face
   and align the eyes more precisely than the coarse detector keypoints.
   The landmark model still runs on the current pixels and predicts a fresh
   mesh. Rapid motion or occlusion can make the previous region a poor fit.
3. **Reacquisition.** When the landmark model's presence score falls below the
   threshold, the Rust tracker discards that face result and its region. If
   too few regions remain for the configured face count, BlazeFace runs on
   the next frame. Once it supplies a candidate, the landmark model can
   accept a new mesh and resume the loop. This uses the same detector-based
   crop as first detection.

For example, a person can start facing the camera and turn toward profile
while the tracker still has a useful region from the last frame. If the
tracker starts at the same final angle, BlazeFace must first find the face
in the full image. If the person turns far enough that the mesh loses the
face, the next attempt faces that same detection step. The two situations
exercise different parts of the pipeline at the same head angle.
[Rust crop selection and presence gating](face-tracking.md)

### What the model cards measured

Google's cards report mean 2D landmark error as a percentage of the annotated
3D distance between the eyes. Both evaluations use 1,700 smartphone selfies
across 17 geographic subregions. In the tracking condition the crop comes
from a previous mesh. The Attention card describes feeding the same image
through the tracking loop for several frames to obtain that crop. In the
condition the cards call *reacquisition*, BlazeFace supplies the crop, as on
the first frame of a clip or after a lost track.
[Attention Mesh model card, pp. 5–6](https://drive.google.com/uc?export=download&id=1tV7EJb3XgMS7FwOErTgLU1ZocYyNmwlf) · [Face Mesh V2 model card, pp. 4–5](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf#page=4)

| Source of the face crop | Legacy Attention | Face Mesh V2 | Relative reduction in error |
| --- | ---: | ---: | ---: |
| Previous mesh during tracking | 3.28% | 2.62% | 20% |
| BlazeFace at first detection or reacquisition | 3.56% | 3.24% | 9% |

V2 placed landmarks more accurately in both conditions, with the larger
gain when the crop came from a previous mesh. Each model had higher error
on detector-guided crops. The detector-guided row measures how well the
mesh fits a face once BlazeFace has supplied a crop. To find out how often
BlazeFace supplies a candidate at a given angle, or how long it takes the
tracker to recover in real video, measure those outcomes separately.

### What a standalone swap could improve

With the same detector and detector settings, V2 could fit a better mesh to
the first crop and to crops from ongoing tracking. Its landmarks and
presence scores can also change which regions are available on the next
frame. That can change when the tracker loses a face or calls the detector
again. The published errors establish a difference in 2D placement, and
the effects on track continuity, pose, and recovery need video replay.

Both cards give similar input guidance. They caution about faces turned
more than 80° away from the camera or with less than half the face visible.
The separate 8° figure concerns residual in-plane roll after the crop is
rotated to align the eyes. The reported results leave the useful head-angle
range open for both first detection and ongoing tracking in our pipeline.
[Attention Mesh model card, pp. 3–5](https://drive.google.com/uc?export=download&id=1tV7EJb3XgMS7FwOErTgLU1ZocYyNmwlf) · [V2 input guidance, pp. 2–3](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf#page=2)

Using identical crops gives an initial check of landmark ordering, scale,
and presence score behavior. The downstream comparison should run each
model through the full Rust tracking loop on the same clips. Compare a
gradual turn with a cold start at the same angle, and log detector misses
separately from rejected mesh fits. Useful outcomes are stable head aim and
pose, fewer lost tracks, shorter recovery, and acceptable latency.
[Replay and acceptance criteria](#verification-and-acceptance-criteria)

## Licensing and developer API implications

The legacy MediaPipe model files in this checkout match the assets in the
official Apache-2.0 MediaPipe 0.10.18 Python wheel byte for byte. The standalone
Face Mesh V2 weights also carry Apache 2.0. The V2 license comes from Google's
model card, and the tested `.task` archive matches the SHA-256 of the bundle
published with the card. [Legacy model provenance](../tflite-runtime/LICENSES.md#mediapipe-model-files) · [V2 license and provenance](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker#license-and-citation)

Distributing the weights under Apache 2.0 calls for including the license and
applicable notices, and marking modified files. The distribution must also
account for the prebuilt inference library's license and dependency notices.
[Apache 2.0 redistribution terms](https://www.apache.org/licenses/LICENSE-2.0#redistribution)

Google publishes API terms for its application-facing MediaPipe features,
including the Face Landmarker interface in the Tasks SDK. Google documents
Face Landmarker as an end-user app feature and explains how to bundle it for
distribution. The API terms still apply when an app calls `FaceLandmarker`
internally. They cover privacy disclosures, consent for Google's metrics
processing where law requires it, and use restrictions.
[App packaging guidance](https://developers.google.com/edge/mediapipe/solutions/setup_flutter) · [MediaPipe API terms](https://developers.google.com/edge/mediapipe/legal/tos)

Section 4(a)(1) of the Google APIs Terms prohibits sublicensing the API or
offering a client that functions substantially the same to third parties. A
developer-facing endpoint that forwards frames to `FaceLandmarker` and returns
its results raises that question. Section 9(c) requires businesses to defend
and indemnify Google and related parties for covered claims arising from API
misuse, terms violations, or data used with the API, unless applicable law
prohibits it. [Google APIs Terms, §§4 and 9](https://developers.google.com/terms)

Path 3 uses the Apache-licensed weights through LiteRT in the Rust tracker.
The standalone integration relies on the model and runtime licenses. An
integration that calls `FaceLandmarker` through the Tasks SDK needs its own
assessment of the API terms, especially if it exposes a developer API.
[V2 model license](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf#page=1) · [Scope of the MediaPipe API terms](https://developers.google.com/edge/mediapipe/legal/tos)

## Verification and acceptance criteria

| Check | Result | What it establishes |
| --- | --- | --- |
| Current pinned bundle | The Rust smoke checker passed for all five models. Attention failed at `Landmarks2TransformMatrix` when registration was omitted and allocated successfully once the operators were registered. | Legacy Attention depends on registration, even on the pinned runtime. |
| Stock LiteRT 2.4.1 with XNNPACK | The four built-in-only models ran. Across one deterministic input per model, all 55,069 output floats matched the pinned bundle bit for bit on the test machine. | Those four model files are compatible with that newer runtime on the tested configuration. |
| TensorFlow 2.22.0 headers | The current patch applied cleanly, and the bridge and six kernel and parser source files passed a C++20 syntax check. | The source check supports a build trial. Configuring, linking, and replaying with that runtime are still pending. |
| LiteRT 2.4.1 `CompiledModel` | Version-2 registration returned success, but tensor preparation failed to resolve the Attention operator. The resolver call used its default version 1. In a diagnostic copy of the model with the opcode versions set to 1, the test reached all 11 stub initialization callbacks. | That registration path needs a fix or an alternative. A prebuilt runtime for path 2 still needs verification with the original model. |
| Standalone V2 on stock LiteRT 2.4.1 | The model ran with XNNPACK and produced finite outputs for all 478 triples and both scores on a zero-filled crop. | The runtime can invoke V2. Real-face output, Rust integration, and downstream tracking and pose are still untested. |

[Current smoke checker](../examples/tflite-runtime-check.rs) · [LiteRT 2.4.1 resolver call](https://github.com/google-ai-edge/LiteRT/blob/v2.4.1/litert/runtime/compiled_model.cc#L535-L566) · [Resolver version default](https://github.com/google-ai-edge/LiteRT/blob/v2.4.1/tflite/mutable_op_resolver.h#L85-L87)

For paths 1 and 2, compare the same model files against the pinned bundle on
fixed input tensors and recorded video. Check landmark and score differences,
detector decisions, and region reuse. The historical checker reported float
encoding differences and failed above an absolute-plus-relative tolerance of
$10^{-5} + 10^{-5} \lvert\mathrm{reference}\rvert$. Check warm latency on the
target CPUs. [Historical replay guide](https://github.com/nui-ai/mediapipe/blob/fd4ea5ff3630a1bbbe9b92e44d115f018ff24490/rust/mediapipe_tracking/parity-testing-guide.md)

For path 3, use the same face regions for an initial check of coordinate scale,
landmark ordering, and presence scores. Then let each tracker select its own
crops during full video replay. Judge downstream head aim and pose stability,
lost tracks, reacquisition time, and latency. Include sequences where a person
turns during tracking and sequences that start or restart at an angle. If an
absolute usable angle or pose accuracy claim matters, use clips with an
independent head orientation reference. [Recording guide](recording-test-clips.md)

For either path that aims to remove the C/C++ build, verify a clean release
build that stages the prebuilt library and model files. Run the packaged
tracker on each intended target and attach the licenses and notices for the
artifacts the package actually contains.

## Current known C/C++ build issue

The Cargo build used to fail at CMake configure when a reused build directory
held a cache for another MediaPipe checkout. The build script now detects the
source path mismatch and passes `--fresh` to CMake. This resolves the checkout
switch failure for the `bundled-runtime` build.
[Cache fix](https://github.com/nui-ai/mediapipe/commit/1bb7f664ceabb6cb29954dd559a432111490185b) · [Cargo runtime build module](../tflite_runtime_build.rs)

The Linux x86-64 build has 16 external source inputs, including six pinned
directly in this repository and ten transitive dependencies. The capture also
records five Git submodule checkouts. XNNPACK is from April 2025, TensorFlow
from September 2024, Protobuf from October 2022, and FarmHash from May 2019.
A clean configure depends on upstream hosts continuing to serve those exact
revisions and archive bytes. A removed download or a changed checksum could
block the build even if the existing sources still compile.
[CMake pins](../tflite-runtime/CMakeLists.txt) · [Archived input manifest and sources](https://github.com/nui-ai/mediapipe-native-sources)

The private `nui-ai/mediapipe-native-sources` repo preserves the complete
prepared source trees for those inputs, including submodules, along with the
original archives, the MediaPipe source snapshot at `3285a0823`, and the three
downloaded face models. Its repeatable script is
`3285a0823-linux-x86_64/capture.py` in the backup repo. A clean network-disabled
rebuild used the archive and passed the smoke check for all five models.
[Capture script](https://github.com/nui-ai/mediapipe-native-sources/blob/main/3285a0823-linux-x86_64/capture.py) · [Offline rebuild](https://github.com/nui-ai/mediapipe-native-sources#rebuild-the-native-bundle-offline)

The installed runtime's notice inventory covers the shipped bundle. Many
of the upstream licenses allow redistribution subject to their terms. Public
release of the full backup would require its own license review, including
the additional files, submodules, and assets in the archived trees.
[Runtime and model notices](../tflite-runtime/LICENSES.md)
