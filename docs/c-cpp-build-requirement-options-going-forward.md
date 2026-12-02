# C/C++ build Requirement Options Going Forward

The `nui-mediapipe` tracking runtime uses an aging TensorFlow Lite snapshot
from September 2024. This note compares three ways to replace it and,
independently, avoid a C/C++ build altogether for inference. It covers the
five models used by Core and Desktop Agent, the implications of keeping or
replacing the legacy Attention face model, and the evidence needed to judge
a change in downstream head tracking.

## Table of contents

- [The two goals](#the-two-goals)
- [TensorFlow and TensorFlow Lite in this codebase](#tensorflow-and-tensorflow-lite-in-this-codebase)
- [Why the runtime is pinned](#why-the-runtime-is-pinned)
- [Three paths forward](#three-paths-forward)
- [What Face Mesh V2 changes](#what-face-mesh-v2-changes)
- [Licensing and developer API implications](#licensing-and-developer-api-implications)
- [Verification and acceptance criteria](#verification-and-acceptance-criteria)
- [Current known C/C++ build issue](#current-known-cc-build-issue)

## The two goals

1. **Replace the aging TensorFlow Lite runtime.** The bundled interpreter
   reports `2.18.0` and comes from a snapshot about 26 months old as of
   December 2026. The Attention bridge relies on that generation's
   experimental custom-operator API and C++ internals. Qualify a maintained
   inference runtime that supports the tracking models and the interfaces
   needed to run them. [Current pin](../native/CMakeLists.txt) · [Attention bridge](../native/tflite_bridge.cc)
2. **Avoid a C/C++ build altogether.** Use a runtime that its maintainers have
   already compiled for each target we ship. Our release build and downstream
   builds package the shared library and model files. Cargo compiles the Rust
   tracker, which calls the library locally at runtime.

Publishing our own prebuilt `libnui_tflite.so` could save Core and Desktop Agent
from compiling it. Producing that library in release CI would still require
our C/C++ build. A prebuilt library from the runtime maintainers can remove
that build from both places. The scope here is the inference runtime and its
operators. [Current build and bundle layout](../native/README.md#build-and-test)

## TensorFlow and TensorFlow Lite in this codebase

TensorFlow is the broader framework used to develop and train models.
TensorFlow Lite is its on-device inference runtime and uses a FlatBuffer
model format. This crate starts with five ready-to-run `.tflite` files. The
build copies the two hand models and downloads three face models. Rust
prepares input tensors, calls the TensorFlow Lite interpreter through its
`TfLite*` C API, and uses the outputs for detection and tracking. The crate
does no TensorFlow training or model conversion at build time or runtime.
[Model staging](../native/stage_models.cmake) · [Rust inference calls](../src/tflite.rs) · [TensorFlow model conversion](https://developers.google.com/edge/litert/conversion/tensorflow/overview)

CMake fetches the full TensorFlow source archive because the pinned revision
includes the interpreter in `tensorflow/lite`. It builds the Lite C target
into `libnui_tflite.so` with XNNPACK and the MediaPipe Attention kernels.
The installed library does inference without the full TensorFlow runtime
or Python. The reported `2.18.0` comes from the TensorFlow source tree's
version macros. Attention needs three MediaPipe operators implemented against
Lite interfaces, which is the main reason the native bridge is coupled to
this source tree. [CMake targets](../native/CMakeLists.txt) · [Lite version header](https://github.com/tensorflow/tensorflow/blob/5329ec8dd396487982ef3e743f98c0195af39a6b/tensorflow/lite/version.h)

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
captured Attention crop. [Dependency pins](../native/CMakeLists.txt) · [Historical runtime comparison](https://github.com/nui-ai/mediapipe/blob/fd4ea5ff3630a1bbbe9b92e44d115f018ff24490/mediapipe/liberated/tflite_runtime/README.md#compare-with-a-reference)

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
[Registration bridge](../native/tflite_bridge.cc) · [TensorFlow patch](../third_party/org_tensorflow_custom_ops.diff) · [Rust loader](../src/tflite.rs)

## Three paths forward

| Path | How it moves off the old revision | What we compile | Tracking model |
| --- | --- | --- | --- |
| **1. Upgrade the patched bundle** | Qualify a newer TensorFlow Lite release and a compatible CPU delegate stack. | The TensorFlow Lite runtime, bridge, and Attention kernels still require our C/C++ build. | Keep all five model files. |
| **2. Use a prebuilt runtime with our own Attention kernels** | Qualify a prebuilt release with a version-aware custom operator interface. | Cargo can compile the ported kernels as Rust. Keeping the kernels in C++ would require compiling a smaller C++ library. | Keep all five model files. |
| **3. Use standalone Face Mesh V2** | Qualify a prebuilt runtime for the four existing built-in-only models and V2. | Cargo compiles the Rust tracker. We package the prebuilt runtime and model assets, which removes the C/C++ build for inference. | Change the face landmark model while keeping the existing detector and tracker. |

**Path 1** starts with the current patch and bridge. A newer source build
provides a narrow experiment because the model files and Rust interface stay
the same. The native build and dependency notices follow the new runtime
release. [TensorFlow 2.22.0 release](https://github.com/tensorflow/tensorflow/releases/tag/v2.22.0) · [Runtime packaging notices](../native/LICENSES.md)

**Path 2** moves the attribute parsing and kernel math out of the TensorFlow
tree. With a Rust port, the tracker registers C-compatible Rust callbacks using
the prebuilt runtime's exported interface. The callbacks read input tensors,
prepare output shapes, and implement the original math. The runtime must
resolve each operator by name at version 2. The Rust implementation must also
match boundary behavior, including the bilinear sampler's half-pixel correction
and handling of samples outside the feature map.
[Operator callback interface](https://github.com/google-ai-edge/LiteRT/blob/main/tflite/core/c/operator.h) · [Existing bilinear kernel](../native/attention_ops/transform_tensor_bilinear.cc)

**Path 3** depends on the standalone model and the inference runtime. The
MediaPipe Tasks SDK implements a full pipeline around the model, including
face association, video smoothing for a single face, and optional blendshapes.
The Rust tracker already has its own pipeline for detection, region reuse,
landmark projection, and optional pose. It can invoke the V2 model within that
pipeline. [Tasks graph](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/cc/vision/face_landmarker/face_landmarker_graph.cc) · [Rust tracking pipeline](face-tracking.md)

## What Face Mesh V2 changes

Face Mesh V2 is `face_landmarks_detector.tflite` inside `face_landmarker.task`.
The standalone model takes a 256 by 256 RGB face crop with values in `[0, 1]`.
It returns 478 XYZ triples, a face presence logit, and a tongue-out score.
Legacy Attention takes a 192 by 192 crop and returns a mesh and separate lip,
eye, and iris tensors. Rust currently merges those tensors into 478 points.
A V2 adapter would normalize the 478 triples by the crop size and apply sigmoid
to the presence logit. The existing pose solver accepts 478 points and fits the
first 468. [V2 model and tensors](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker#sub-model-face_landmarks_detectortflite) · [Presence decoding in Tasks](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/cc/vision/face_landmarker/face_landmarks_detector_graph.cc) · [Rust pose semantics](face-landmark-geometry.md)

### Published accuracy

Google's model cards describe evaluations on 1,700 smartphone selfies across
17 geographic subregions. Both report mean 2D landmark error as a percentage
of the distance between the eyes. [Attention Mesh model card](https://drive.google.com/uc?export=download&id=1tV7EJb3XgMS7FwOErTgLU1ZocYyNmwlf) · [Face Mesh V2 model card, p. 5](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf#page=5)

| Source of the face crop | Legacy Attention | Face Mesh V2 | Relative reduction in error |
| --- | ---: | ---: | ---: |
| Previous landmarks during tracking | 3.28% | 2.62% | 20% |
| BlazeFace at acquisition or reacquisition | 3.56% | 3.24% | 9% |

BlazeFace is the short-range detector that runs on a 128 by 128 view of the
full frame. Its bounding box and rough eye points guide the first rotated
crop. During ongoing tracking, the previous frame's dense landmarks guide
the crop, usually with a more precise estimate of the face outline and eye
positions. Both modes sample the crop from the current original frame.
[Detector and crop selection](face-tracking.md#from-image-to-landmarks)

Better alignment helps explain why both mesh models place landmarks more
accurately during tracking. The reacquisition score measures landmark placement
on crops supplied by BlazeFace. A mesh-only swap still uses BlazeFace to find
a face from a full frame.

Both cards caution about faces turned more than 80° away from the camera or
with less than half the face visible. Both specify about 8° of residual roll
tolerance after aligning the eyes in the crop. The benchmark measures 2D
landmark locations. Reliable detection by head angle, tracking through profile
views, and 3D head-pose error remain open for a side-by-side comparison.
[Attention Mesh model card, pp. 3–5](https://drive.google.com/uc?export=download&id=1tV7EJb3XgMS7FwOErTgLU1ZocYyNmwlf) · [V2 input guidance and metrics, pp. 2–4](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf#page=2)

## Licensing and developer API implications

The MediaPipe v0.10.13 source and the standalone Face Mesh V2 weights carry
Apache 2.0. A byte comparison found all five legacy model assets in the official
v0.10.13 Python wheel with matching content. The V2 license comes from Google's
model card, and the tested `.task` archive matches the SHA-256 of the bundle
published with the card. [Legacy distribution](https://pypi.org/project/mediapipe/0.10.13/#files) · [V2 license and provenance](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker#license-and-citation)

Distributing the weights under Apache 2.0 calls for including the license and
applicable notices, and marking modified files. The distribution must also
account for the prebuilt inference library's license and dependency notices.
[Apache 2.0 redistribution terms](https://www.apache.org/licenses/LICENSE-2.0#redistribution)

Google publishes API terms for using the **MediaPipe Solution APIs**, including
Tasks. Google documents Face Landmarker as an end-user app feature and explains
how to bundle it for distribution. The API terms still apply when an app calls
Tasks internally. They cover privacy disclosures, consent for Google's metrics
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
The published MediaPipe API terms address use of the Solution APIs. The
standalone integration relies on the model and runtime licenses. An integration
that calls the Tasks SDK needs its own assessment of the API terms, especially
if it exposes a developer API. [V2 model license](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf#page=1) · [Scope of the MediaPipe API terms](https://developers.google.com/edge/mediapipe/legal/tos)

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
[Cache fix](https://github.com/nui-ai/mediapipe/commit/1bb7f664ceabb6cb29954dd559a432111490185b) · [Build script](../native_build.rs)

The Linux x86-64 build has 16 external source inputs, including six pinned
directly in this repository and ten transitive dependencies. The capture also
records five Git submodule checkouts. XNNPACK is from April 2025, TensorFlow
from September 2024, Protobuf from October 2022, and FarmHash from May 2019.
A clean configure depends on upstream hosts continuing to serve those exact
revisions and archive bytes. A removed download or a changed checksum could
block the build even if the existing sources still compile.
[CMake pins](../native/CMakeLists.txt) · [Archived input manifest and sources](https://github.com/nui-ai/mediapipe-native-sources)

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
[Runtime and model notices](../native/LICENSES.md)
