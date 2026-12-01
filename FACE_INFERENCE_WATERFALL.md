# Face inference and tracking

The Rust face tracker takes an RGB8 frame and returns a `face::FrameResult`.
Each accepted face contains its landmarks, global presence score, and the
region predicted for the next frame. The frame result also indicates whether
the detector ran. Core can compute pose separately from an accepted face.
[Tracker implementation](rust/mediapipe_tracking/src/face.rs)

A region of interest (ROI) is a rotated rectangle in normalized image
coordinates. It describes where to crop one face candidate for the landmark
model. Either the detector or landmarks from the previous frame can supply
that rectangle.

## From image to landmarks

1. **Choose the candidate regions.** The short-range face detector runs when
   the tracker has fewer retained regions than `max_faces`, or on every frame
   with `use_previous_landmarks` disabled. It takes a letterboxed 128×128 input,
   filters detections by `min_detection_confidence`, and projects the
   surviving boxes and keypoints back into the frame. The eye keypoints
   orient each rectangle. The crop is square in pixels and enlarged by 1.5.
2. **Merge detected and retained regions.** When their bounding rectangles
   have intersection over union greater than 0.5, the later region replaces
   the earlier one. Retained regions are considered after detector regions.
3. **Run the landmark model for each region.** The tracker samples a rotated
   192×192 crop and invokes the Base or Attention model with TensorFlow Lite.
   Base produces a 468-point XYZ tensor and a face presence logit. Attention
   also produces separate XY tensors for 80 lip points, 71 points for each
   eye, and five points for each iris.
4. **Apply the presence gate.** The tracker converts the logit with a sigmoid.
   A score below `min_tracking_confidence` discards the attempt. A score equal
   to the threshold is accepted.
5. **Decode and project accepted landmarks.** Base returns 468 points.
   Attention refines lip and eye XY, adds both irises, and uses the
   surrounding eye landmarks for iris Z. It returns 478 points. Both modes
   project the crop coordinates into the input image.
6. **Predict the next region.** The accepted landmarks define a new
   rectangle, oriented by the outer-eye points at indices 33 and 263 and
   enlarged to a square crop. The result carries it in
   `Face::rect_from_landmarks`. When reuse is enabled, the tracker retains it
   for the next frame.

[Region operations](rust/mediapipe_tracking/src/roi.rs) · [Landmark decoding](rust/mediapipe_tracking/src/face_landmarks.rs)

## How presence affects tracking

An attempt rejected by the presence gate contributes neither a face result
nor a next-frame tracking region. If the remaining regions are fewer than
`max_faces`, the detector runs on the next frame and can reacquire the face.
Call `Tracker::reset` before starting an independent sequence to clear the
retained regions.

The model invocation has already completed when the gate runs. Early
rejection saves landmark decoding, projection, next-region calculation, and
any downstream pose work. A lower threshold can keep an unreliable region
alive and change when detection runs. This matters when interpreting a
threshold experiment, since the change affects subsequent input crops as
well as which faces are visible to the caller.

The public result contains accepted faces only. An empty result leaves the
caller with the detector-ran flag, but no rejected score or landmarks.
Diagnostics for every landmark attempt would need to distinguish the model's
outputs from the decision to retain its region. A detector that produced no
candidate has no corresponding landmark attempt.

## Optional pose

Call `geometry::FaceGeometry::estimate` with accepted landmarks, the original
frame dimensions, and the virtual camera's vertical field of view. The
estimator uses the 468 mesh points in either mode and returns the fitted
canonical-to-runtime pose. If the landmark cloud is too compact for a stable
fit, the estimator returns no pose. Core can keep the accepted landmarks
in that case. [Coordinate and pose semantics](FACE_LANDMARK_GEOMETRY.md)
