# MediaPipe tracking licenses and source

The move to a Rust tracking crate ported specific OpenCV image operations and
introduced a build that stages `libnui_tflite.so` for Core and Desktop
Agent. The OpenCV notices follow those operations into the Rust tracker. The
other license files and the Eigen source accompany code that the CMake build
includes in `libnui_tflite.so` or obtains for that build.

The paths below are relative to `licenses/` in the output directory that holds
`libnui_tflite.so` and the tracking models. This document is installed there as
`README.md` so recipients can identify the notices and find the corresponding
Eigen source.

## MediaPipe source and attribution

MediaPipe uses Apache 2.0. When redistributing its code or adaptations, supply
the license, identify changes in the modified files, and retain the applicable
upstream copyright and other notices in the distributed source. Section 4(d)
also requires applicable attributions from a `NOTICE` file when the upstream
distribution supplies one. This checkout has no top-level MediaPipe `NOTICE`
file. The bundle installs the complete root `LICENSE` as `mediapipe/LICENSE`,
including any notices in the license file itself. [Apache 2.0, section 4](https://www.apache.org/licenses/LICENSE-2.0)

The Rust sources identify the port of the liberated hand and face trackers, the
Attention refinement mappings from the face graph, the ROI padding adapted from
`image_to_tensor_utils.cc`, and the pose fit and projection adapted from the
face geometry sources. The ROI and pose modules carry the applicable upstream
copyright lines. The retained C++ Attention operators and face geometry source
metadata carry their MediaPipe copyright headers in the source tree.

## MediaPipe model files

The two hand models and three face models in `mediapipe/modules/` are
unmodified files from the MediaPipe Authors. All five match the files in the
official MediaPipe 0.10.18 Python wheel byte for byte. The wheel declares
Apache 2.0 and ships the same `LICENSE` that this project includes at
`licenses/mediapipe/LICENSE` in the runtime bundle. [Upstream release](https://pypi.org/project/mediapipe/0.10.18/)

The face model files match the exact revisions previously downloaded by the build.

| Face model and original download | SHA-256 |
| --- | --- |
| [Short-range detector](https://storage.googleapis.com/mediapipe-assets/face_detection_short_range.tflite?generation=1677044301978921) | `bbff11cebd1eb27a1e004cae0b0e63ec8c551cbf34a4451148b4908b8db3eca8` |
| [Base face landmarks](https://storage.googleapis.com/mediapipe-assets/face_landmark.tflite?generation=1676316347980492) | `1055cb9d4a9ca8b8c688902a3a5194311138ba256bcc94e336d8373a5f30c814` |
| [Attention face landmarks](https://storage.googleapis.com/mediapipe-assets/face_landmark_with_attention.tflite?generation=1676415468821650) | `e06a804e0144f9929eda782122916b35d60c697c3c9344013ca2bbe76a6ce2b4` |

## OpenCV routines ported to Rust

The crop in `src/preprocess.rs` adapts the OpenCV 4.10.0
implementations of rotated rectangle corners, perspective transformation and
sampling, and the LU solve used to fit a homography. The Rust implementation
preserves arithmetic and rounding choices needed for tracking parity. The
ported code still carries the relevant redistribution notices when it is
distributed as Rust source or compiled into an app. [OpenCV licensing](https://opencv.org/license/) · [Apache 2.0 redistribution terms](https://www.apache.org/licenses/LICENSE-2.0)

| Installed file | Why it is included |
| --- | --- |
| `opencv-4.10.0/README.md` | Maps the Rust functions to specific upstream files and describes how the port adapted them. |
| `opencv-4.10.0/LICENSE` | Reproduces the OpenCV 4.10.0 license, including Apache 2.0, which `matrix_decomp.cpp` references for the LU routines. |
| `opencv-4.10.0/types.cpp.NOTICE` | Retains the copyright notices, BSD-style terms, and disclaimer from the file that defines `RotatedRect::points`. |
| `opencv-4.10.0/imgwarp.cpp.NOTICE` | Retains the copyright notices, BSD-style terms, and disclaimer from the file that supplies the perspective transformation and sampling routines. |

## CMake dependency notices

The build copies these files from the selected source trees. For dependencies
using the notice-copy rule, it includes any upstream `NOTICE`, `NOTICE.txt`, or
`NOTICE.md` alongside the license so the upstream attributions travel with the
bundle.

| Installed file | License or notice and what it covers |
| --- | --- |
| `mediapipe/LICENSE` | Apache 2.0 for MediaPipe code, including the tracking code and C++ Attention operator registrations. |
| `tensorflow/LICENSE` | Apache 2.0 for the TensorFlow Lite interpreter, kernels, and parser code adapted by our custom-operator patch. |
| `xnnpack/LICENSE` | BSD-3-Clause terms for the CPU inference kernels used by the TFLite delegate. |
| `cpuinfo/LICENSE` | BSD-2-Clause terms for CPU feature detection used by XNNPACK and Ruy. |
| `pthreadpool/LICENSE` | BSD-2-Clause terms for the worker thread pool used by XNNPACK. |
| `FXdiv/LICENSE` | MIT terms for the fast integer division headers used by the runtime dependencies. |
| `FP16/LICENSE` | MIT terms for the half-precision conversion headers used to compile the runtime. |
| `abseil-cpp/LICENSE` | Apache 2.0 for the C++ utilities used by TensorFlow Lite. |
| `farmhash/COPYING` | MIT terms and copyright notice for the hashing routines used by TensorFlow Lite. |
| `fft2d/readme2d.txt` | Takuya Ooura's copyright and permission text carried by the FFT source used by TensorFlow Lite. See the [author's distribution terms](https://www.kurims.kyoto-u.ac.jp/~ooura/fft.html). |
| `flatbuffers/LICENSE` | Apache 2.0 for the code TensorFlow Lite uses to read model files. |
| `gemmlowp/LICENSE` | Apache 2.0 for low-precision matrix operations used by TensorFlow Lite. |
| `ml_dtypes/LICENSE` | Apache 2.0 for numeric type definitions used by TensorFlow Lite. |
| `ml_dtypes/LICENSE.eigen` | The MPL 2.0 text that `ml_dtypes` supplies for the Eigen code in its source distribution. The runtime's compiled Eigen headers are supplied in the archive below. |
| `ruy/LICENSE` | Apache 2.0 for the matrix multiplication library used by TensorFlow Lite. |
| `neon2sse/LICENSE` | Intel's copyright and redistribution terms for the NEON compatibility headers. Included when the build fetches them. |
| `kleidiai/Apache-2.0.txt` | Apache 2.0 terms from the KleidiAI upstream license directory. Included when XNNPACK builds with KleidiAI for Arm. |
| `kleidiai/BSD-3-Clause.txt` | BSD-3-Clause terms from the same KleidiAI license directory. |

## Eigen source

The Rust face-pose solver uses nalgebra for its matrix operations. Eigen still
appears in the bundle because TensorFlow Lite compiles Eigen headers into the
shared library. MPL 2.0 §3.2 requires the distributor of that binary to make the
covered source available and tell recipients how to obtain it. This bundle
supplies that source directly. [Mozilla Public License 2.0](https://www.mozilla.org/en-US/MPL/2.0/)

| Installed file | Why it is included |
| --- | --- |
| `eigen/eigen-source.tar.gz` | Supplies the `Eigen/` and `unsupported/Eigen/` headers from the exact source tree used by the build, with their license files. |
| `eigen/COPYING.MPL2` | MPL 2.0 text for the covered Eigen code compiled into the runtime. |
| `eigen/COPYING.README` | Eigen's explanation of its primary license and the terms that apply to additional code in its source tree. |
| `eigen/COPYING.APACHE` | Apache 2.0 terms carried by Eigen for portions under that license. |
| `eigen/COPYING.BSD` | BSD terms and attribution carried by Eigen for covered third-party code. |
| `eigen/COPYING.MINPACK` | The University of Chicago's MINPACK terms and copyright notice carried by Eigen. |

Run `tar -xzf eigen/eigen-source.tar.gz` from the installed licenses directory
to extract the source.

## Including these files in an application package

Keep the complete `licenses/` directory with the runtime and models when shipping
this bundle in a Core or Desktop Agent package. If the installer puts the files
in a shared documentation directory, identify that location in the package's
third-party notices so recipients can find the Eigen source. Include the OpenCV
notices when the package embeds the Rust tracker.

The final package also needs the notices and any source information for its
other dependencies and assets. Generate those from the dependencies enabled for
that release, and check the contents of the finished package. The MediaPipe
build produces the same layout for each build so package scripts can copy it as
a unit and take updated notices and Eigen source when the CMake dependency pins change.
