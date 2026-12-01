# Face landmark geometry and its interpretation

The Rust face tracker returns image-normalized landmarks. An optional pose
estimator uses those landmarks and a canonical face to fit a 3D similarity
transform. The landmark coordinates, tracking rectangle, and pose describe
different coordinate spaces.

## Table of contents

- [What the face landmark model returns](#what-the-face-landmark-model-returns)
- [How the model learns relative Z](#how-the-model-learns-relative-z)
- [How the tracker projects crop landmarks](#how-the-tracker-projects-crop-landmarks)
- [How reliably three-dimensional are the landmarks?](#how-reliably-three-dimensional-are-the-landmarks)
- [The surrounding geometry](#the-surrounding-geometry)
  - [Tracking rectangles](#tracking-rectangles)
  - [Crop and viewport transforms](#crop-and-viewport-transforms)
  - [Fixed topology and the canonical face](#fixed-topology-and-the-canonical-face)
  - [Metric face reconstruction](#metric-face-reconstruction)
  - [The facial pose transformation matrix](#the-facial-pose-transformation-matrix)
- [Attention landmarks and related models](#attention-landmarks-and-related-models)
- [Rust API](#rust-api)
- [Sources](#sources)

## What the face landmark model returns

The Base face-landmark model receives a normalized 192 by 192 crop containing one candidate face. It directly regresses 468 ordered points, with three floating-point values per point, and a separate face-wide presence value. Each landmark index has a stable semantic and topological meaning across frames and subjects.

The Attention variant returns the same 468-point mesh together with specialized tensors for the lips, both eyes, and both irises. The implementation combines these into 478 points. The specialized lip and eye tensors improve localization around those regions, while the ten additional points describe the two irises.

The public screen-landmark coordinates have these semantics:

- X is horizontal position normalized by the input image width.
- Y is vertical position normalized by the input image height.
- Z is learned relative depth, scaled approximately like normalized X.
- Smaller Z values indicate positions closer to the camera.
- Depth near the center of the head acts approximately as the Z origin.

Calling all three values “normalized coordinates” can be misleading. X and Y are directly tied to the viewport. Z is not a normalized camera-space distance and is not constrained to the same interval as X and Y. Landmarks may also lie outside the nominal image interval when part of a face extends beyond the frame.

The Rust result carries each landmark as an XYZ triple and includes one
presence score for the whole face. That score measures the model's confidence
that the crop contains a face. Individual points have no confidence output.

## How the model learns relative Z

The landmark model learns Z as a direct regression target during training. It does not triangulate points, consult a depth sensor, or run a geometric depth formula during inference.

MediaPipe trained the face model with multiple objectives. Synthetic rendered faces supplied known three-dimensional vertex coordinates because the renderer knew the source mesh and camera pose. Annotated real photographs supplied two-dimensional semantic-contour supervision where dependable dense 3D ground truth was unavailable. A shared network learned from both, allowing synthetic 3D supervision to transfer to real facial appearance while real images improved localization and robustness outside the synthetic visual domain.

The training process was also iteratively bootstrapped with increasingly difficult cases, including oblique views, expressions, and occlusions. Accurate face cropping removes much of the translation, scale, and in-plane rotation variation before inference, leaving more model capacity for surface-coordinate prediction.

From a single crop, the network can associate visual patterns with depth-related structure:

- yaw and pitch create characteristic foreshortening;
- the nose, cheek, jaw, and eye contours move predictably with pose;
- near-side features occlude far-side features;
- facial symmetry constrains plausible shape;
- shading and perspective provide weak additional cues; and
- human facial anatomy occupies a comparatively narrow statistical family.

Nevertheless, monocular depth is fundamentally ambiguous. Different faces and depths can produce nearly the same pixels. Where the image cannot determine a unique shape, the network predicts a statistically plausible result based on its learned face prior. Relative Z is therefore a mixture of image evidence, inferred head pose, and the expected anatomy represented by the training data.

The model’s output coordinate system deliberately preserves only relative depth. It is suited to describing coarse surface shape and orientation, but contains no physical unit, calibrated camera distance, or independently measured personal anatomy.

## How the tracker projects crop landmarks

The tracker runs either `face_landmark.tflite` or
`face_landmark_with_attention.tflite` on each candidate region. The raw mesh
tensor contains coordinates in the 192×192 model-input coordinate system.

Decoding divides raw X by 192, raw Y by 192, and raw Z by 192. The subsequent viewport projection:

1. recenters X and Y around the middle of the crop;
2. rotates them by the face region’s in-plane rotation;
3. scales them by the face region’s width and height;
4. translates them to the face region’s center in the original image; and
5. scales Z by the face region’s width, following the weak-perspective convention that Z uses the same scale as X.

This processing relocates the predicted surface from crop coordinates into input-image coordinates. It does not add new depth information. In particular, the rectangle’s image position does not become a camera-space translation, and its apparent size does not by itself become an absolute distance.

For Attention results, the implementation first copies the Base mesh XYZ values. Specialized lip and eye predictions replace X and Y at their corresponding indices but leave the Base mesh Z values in place. Each iris obtains specialized X and Y values, while its Z is assigned from the average Z of surrounding eye landmarks. Attention therefore improves fine two-dimensional placement much more than it improves depth.

## How reliably three-dimensional are the landmarks?

The most accurate description is **screen-anchored 2.5D geometry**.

X and Y are usually the strongest outputs because they are directly constrained by visible image features and real-image annotation. They can still jitter, drift under occlusion, or follow an incorrect facial feature when the crop is poor, but they are intended to locate actual pixels.

Z is useful for:

- coarse front-to-back ordering;
- estimating head orientation;
- producing a plausible face surface for rendering;
- measuring relative motion within a stable capture; and
- helping distinguish some expression changes from rigid head motion.

Z is less suitable for:

- physical distance measurement;
- millimetre-accurate facial dimensions;
- medical or biometric surface reconstruction;
- comparing absolute facial size across unrelated cameras or subjects; and
- treating every local depth deformation as observed rather than inferred.

There is also no independent confidence value for each Z coordinate. The face-wide presence score says whether the model considers the crop to contain a reasonably aligned face; it does not quantify the accuracy of individual vertices or their depth.

The pose fit inherits the monocular model's uncertainty and adds assumptions
about the virtual camera and canonical face.

## The surrounding geometry

Several geometric objects participate in the pipeline. Some describe image preprocessing, some describe tracking, and some describe a reconstructed 3D scene. Their similar matrix and rectangle vocabulary should not obscure their different meanings.

### Tracking rectangles

The face detector and landmark tracker use rotated, image-normalized rectangles. A rectangle contains a center, width, height, and counter-clockwise in-plane rotation.

A detector-derived rectangle begins with the detector’s face box and keypoints, is oriented using a keypoint pair, enlarged by a factor of 1.5, and made square for landmark inference. After successful landmark inference, a new rectangle is derived from the landmark cloud, oriented using landmarks 33 and 263 around the eyes, enlarged, and retained as the likely search region for the next frame.

The tracker returns this rectangle as `Face::rect_from_landmarks`. Its
center, size, and angle describe the crop used for tracking in image space.

### Crop and viewport transforms

The RGB cropper builds a 3×3 inverse homography for mapping output pixel
positions back onto the source image. The tracker separately projects decoded
landmarks from crop to viewport coordinates using the ROI center, size, and
rotation. These transforms describe image sampling and viewport placement.
The pose matrix described below maps canonical 3D points into camera space.

### Fixed topology and the canonical face

Landmark indices imply a fixed facial topology. MediaPipe provides named connection sets for the lips, eyes, eyebrows, irises, nose, face oval, and dense tessellation. These connections are static data rather than per-frame inference results.

MediaPipe also ships a canonical 468-vertex face mesh. It supplies:

- canonical XYZ positions expressed in centimetres;
- UV texture coordinates;
- triangular topology; and
- a weighted landmark subset used for pose fitting.

The canonical mesh is a reference human face, not a measurement of the current subject. It gives a stable local coordinate system, a standard scale, and a surface onto which applications can model glasses, masks, textures, and other assets.

The crate embeds the canonical metadata. The pose estimator caches the
weighted canonical basis and reuses it across frames.

### Metric face reconstruction

The Rust estimator ports MediaPipe's screen-to-metric reconstruction to a
right-handed coordinate system. It uses a top-left input image origin, a
1-centimetre virtual near plane, and the supplied vertical field of view.
The historical reference used a vertical field of view of 63 degrees.

The reconstruction proceeds as follows:

1. The vertical field of view and near distance define the virtual camera’s near-plane height. The input frame’s aspect ratio defines its width.
2. Map normalized screen X and Y onto that near-plane rectangle. Scale relative Z like X, preserving the landmark model’s weak-perspective convention.
3. Fit the canonical face directly to this projected cloud. The fit’s uniform scale provides an initial conversion for relative Z without first pretending that Z is an absolute camera-space depth.
4. Subtract the landmark cloud’s mean Z offset, add the virtual near distance, and divide that complete depth expression by the initial scale. Perspective-unproject each near-plane X/Y point along its camera ray to the resulting provisional depth.
5. Fit the canonical face to this provisional metric cloud. The resulting second scale is the multiplicative correction exposed by the first perspective reconstruction.
6. Repeat the Z conversion and perspective unprojection with the product of the first and second scales. This produces the final right-handed runtime metric landmark cloud.
7. Solve a weighted Procrustes problem from the canonical landmarks to the runtime metric landmarks. The static geometry asset identifies which canonical vertices participate in the fitting basis and assigns each selected vertex its influence weight.

The Procrustes fit minimizes the weighted squared distances between corresponding canonical and runtime points under one uniform scale, one proper rotation, and one translation. Internally, square-root weights turn that objective into ordinary matrix least squares. Weighted centering removes translation, a singular-value decomposition of the cross-covariance supplies the best rotation without reflection, scalar projection supplies scale, and the weighted mean residual supplies translation.

[`specs/FACE_GEOMETRY_PROCRUSTES_BOOTSTRAP.md`](specs/FACE_GEOMETRY_PROCRUSTES_BOOTSTRAP.md) explains why this conversion invokes the complete weighted Procrustes solver three times, why the first two invocations retain only scale, and how those scales bootstrap the perspective reconstruction used by the final pose fit.

The Rust estimator returns the fitted transform. The reconstructed metric
landmarks are intermediate values used to obtain that transform.

The word “metric” describes the chosen coordinate system and its canonical centimetre scale. It does not guarantee that the reconstructed subject has the true physical size of the canonical model. Translation and scale accuracy depend on the assumed field of view, the weak-perspective depth predictions, landmark accuracy, and how closely the subject’s face resembles the canonical size and proportions.

Supplying a vertical field of view close to that of the real camera improves the interpretation. The existing environment is still simpler than a full camera calibration: it does not expose an arbitrary focal matrix, principal point, skew, or lens distortion model.

### The facial pose transformation matrix

The pose describes the fitted placement of the canonical face. It contains
scale and translation as well as orientation, and acts on homogeneous
column vectors. The Rust `nalgebra::Matrix4<f32>` stores its entries in
column-major order.

It is a 4 by 4 canonical-to-runtime similarity transform containing:

- one uniform scale;
- a proper rotation without reflection;
- a translation; and
- a final homogeneous row of `[0, 0, 0, 1]`.

The weighted Procrustes basis favors facial regions intended to distinguish rigid head-pose change from expression deformation. The transform is computed downstream from the screen landmarks and canonical face; it is not another hidden neural-network tensor.

The matrix is useful for aligning a canonical-space asset with the detected face, extracting head orientation, and following relative translation and scale. Its rotation is often practically valuable for AR even when physical scale is imperfect. Translation and absolute scale should be described as model-and-prior-derived estimates unless the entire camera and subject setup has been independently calibrated.

## Attention landmarks and related models

Attention adds ten iris landmarks at indices 468–477, arranged as two groups
of five. Each group has a center and four boundary points. The model supplies
their XY coordinates, and the decoder derives their Z from surrounding eye
landmarks. The pose fit uses the first 468 points, including the refined
lip and eye XY coordinates.

MediaPipe's separate iris-depth algorithm uses apparent iris diameter and
camera focal length. Near the image center it estimates distance as
`11.8 mm × focal length in pixels / iris diameter in pixels`. That calculation
needs calibrated focal length and reliable iris boundaries. It assumes an
average physical iris size. The Rust tracker supplies the iris landmarks.

MediaPipe Tasks also has a separate blendshape model that predicts 52
expression coefficients from a subset of landmark XY coordinates. Those
coefficients represent controls such as blink, jaw opening, and smiling.
The Rust tracking crate exposes the landmark geometry used as input to such
a model.

## Rust API

`face::Tracker::process` returns the accepted faces and whether detection ran.
Each `face::Face` contains landmarks, a face-wide presence score, and its
predicted tracking rectangle. The [inference walkthrough](FACE_INFERENCE_WATERFALL.md)
describes how those rectangles are reused.

Use `geometry::FaceGeometry::canonical()` for the canonical mesh embedded in
the crate or `FaceGeometry::from_metadata` for a compatible binary metadata
asset. Call `estimate` with an accepted face's points, source image width and
height, and vertical field of view in degrees. It returns a pose matrix, no
pose for a compact landmark cloud, or an error for invalid inputs or a
failed fit.

## Sources

- [Rust landmark decoding and Attention refinement](rust/mediapipe_tracking/src/face_landmarks.rs)
- [Viewport projection](rust/mediapipe_tracking/src/roi.rs)
- [Rust pose estimator and weighted fit](rust/mediapipe_tracking/src/geometry.rs)
- [Canonical mesh and landmark weights](mediapipe/tasks/cc/vision/face_geometry/data/geometry_pipeline_metadata_landmarks.pbtxt)
- [Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs](https://research.google/pubs/real-time-facial-surface-geometry-from-monocular-video-on-mobile-gpus/)
- [Attention Mesh](https://arxiv.org/abs/2006.10962)
- [MediaPipe Iris and depth estimation](https://research.google/blog/mediapipe-iris-real-time-iris-tracking-depth-estimation/)
