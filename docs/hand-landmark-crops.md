# Hand landmark crops across frames

The Rust hand tracker processes one image at a time and carries crop geometry
from one call to the next. The **palm detector** finds palms in the full image.
The **hand landmark model** estimates 21 points at the wrist and along the
fingers from one hand crop at a time. A **crop** describes the part of the image
to sample, using a center, a width, a height, and a rotation angle.

## 1. Frame and crop coordinates

- **Source-image pixels** measure positions and distances in the original
  frame, before resizing for either model.
- **Image-normalized coordinates** express X and width as fractions of the
  frame width, and Y and height as fractions of the frame height. The tracker
  stores crop centers and sizes in these units. A crop that is square in pixels
  can have different normalized width and height values on a rectangular frame.
- **Crop axes** follow the edges of the rotated rectangle. Crop-up runs from
  the wrist toward the fingers when the crop is oriented around a hand.
  Crop-horizontal is perpendicular to crop-up. [Rectangle geometry](../src/roi.rs#L6)

## 2. Choose a crop for the current frame

### 2.1 Prepare the palm detector input

The list of crops to reuse starts empty when the stream begins. The tracker
runs palm detection when that list contains fewer crops than the configured
hand count, `max_hands`.

1. **Letterbox the full frame to 192 × 192.** Letterboxing extends the sample
   area equally on both sides of the shorter dimension so the image can be
   resized to the model input without stretching. For a wide frame, the added
   area is above and below the image. For a tall frame, it is on the left and
   right. A square frame needs zero padding. The detector reads pixels outside
   the image as black.
2. **Run the detector.** It supplies palm boxes and seven keypoints per
   detection. A keypoint is a model-estimated reference location on the hand.
   The detector filters by confidence and merges overlapping detections.
3. **Map detections back into the original frame.** Remove the letterbox
   offsets and rescale the box and keypoints so their coordinates refer to
   the original image.

[Palm detector](../src/hand/palm.rs#L76)

### 2.2 Turn a palm box into a square landmark crop

1. **Orient the box.** Use the direction from palm keypoint 0 to keypoint 2
   as crop-up, with the box center as the center of rotation.
2. **Shift the center.** Move it along crop-up by half the oriented box's
   height, measured before squaring and scaling.
3. **Set the square size.** Take the longer of the box's two sides in
   source-image pixels and multiply it by 2.6. Give the crop that width and
   height, using the shifted center and the angle from step 1.

[Palm box expansion](../src/hand/palm.rs#L98) · [Center and size calculation](../src/roi.rs#L30)

### 2.3 Select the landmark crops

The tracker considers the expanded palm crops first, then the crops computed
from the previous processed frame's landmarks. A later candidate removes an
earlier one when their intersection over union exceeds 0.5. Intersection over
union is the shared area divided by the total area covered by either box. For
this check, the tracker places each candidate's box along the image axes using
its center, width, and height. This gives an overlapping tracking crop priority
over a fresh palm crop. The tracker runs the landmark model on each surviving
crop. [Candidate order](../src/hand.rs#L157) · [Overlap check](../src/roi.rs#L96)

## 3. Sample the crop and map landmarks into the frame

### 3.1 Sample the 224 × 224 landmark input

1. **Convert the selected crop to source pixels** using the current frame's
   width and height.
2. **Check whether it needs letterboxing.** A square crop gets zero padding.
   The tracker has already squared both the expanded palm crop and the crop
   from the previous frame's landmarks. For a stream with a fixed ratio of
   frame width to height, these crops arrive square. A manually supplied
   rectangle or a crop reused on a frame with a different width-to-height
   ratio can be non-square in source-image pixels. In that case, the sampler
   pads the shorter axis symmetrically and records the padding on each axis
   to map the landmarks back after inference.
3. **Sample the square from the current frame.** The sampler reads pixels
   throughout the square, including neighboring pixels in any area added by
   letterboxing. Where the square extends beyond the frame, it repeats the
   nearest edge pixel. It sends the landmark model a 224 × 224 array of RGB
   values scaled to the range from 0 to 1.

[Landmark crop sampler](../src/hand.rs#L216) · [Letterbox calculation](../src/preprocess.rs#L91) · [Edge sampling](../src/preprocess.rs#L52)

### 3.2 Map the model's landmarks back into the frame

The model reports each landmark's X and Y in its 224 × 224 input coordinates,
with a separate Z value for relative depth. The tracker accepts a result when
the hand presence score, the model's confidence that the crop contains a hand,
meets the configured threshold.

1. **Express X and Y as fractions of the model input** by dividing each by 224.
2. **Undo the letterboxing.** On each axis, subtract the fraction added at the
   start of that axis and divide by the fraction occupied by the original crop.
   The coordinates now refer to the selected rectangle before letterboxing.
3. **Project into the frame.** The tracker recenters the crop coordinates,
   rotates them by the selected crop's angle, scales them by its normalized
   width and height, and adds its center. The resulting image-normalized X and
   Y coordinates are the ones used to build the next crop.

[Landmark output decoding](../src/hand.rs#L340) · [Projection](../src/roi.rs#L60) ·
[Hand landmark model inputs and outputs](hand-landmark-model.md#model-inputs-and-outputs)

## 4. Build the crop for the next processed frame

### 4.1 Fit a rectangle to selected landmarks

Fitting here means finding the bounding rectangle for a set of points along
two specified axes. The tracker computes both the axes and the bounds from the
current frame's landmarks.

1. **Set crop-up from the wrist toward the fingers.** A base knuckle is
   where a finger meets the palm. Take a weighted average of the index,
   middle, and ring base knuckles using weights of 25%, 50%, and 25%,
   respectively. Apply these weights to X and Y. The direction from the
   wrist to that point defines crop-up. The perpendicular direction defines
   crop-horizontal.
2. **Measure 12 of the 21 landmarks along those axes** in source-image
   pixels. The 12 points are

   - The wrist.
   - Three thumb joints.
   - The base knuckle and the first bending joint beyond it on each of the
     index, middle, ring, and little fingers.

3. **Find the edges and center.** The minimum and maximum coordinates along
   each crop axis give the opposing edges. The midpoint of each pair of edges
   gives the rectangle's center, which the tracker maps back into the image.
   The **fitted height** is the maximum minus the minimum crop-up coordinate,
   which gives the distance from the bottom edge to the top edge. The
   **fitted width** is the maximum minus the minimum crop-horizontal
   coordinate. Both are measured before shifting the center, squaring, or
   scaling.

[Landmark rectangle fit](../src/hand.rs#L429)

### 4.2 Shift, square, and pass the crop forward

1. **Shift the fitted center toward the fingers** by 10% of the fitted
   height. The shift gives the fingertips more room within the square.
2. **Set both sides to twice the longer fitted side** in source-image pixels.
   The square uses the shifted center and the angle calculated from the wrist
   and base knuckles.
3. **Store the new square.** The tracker replaces its saved crops with the
   squares from this frame's accepted landmark results. A crop computed on
   frame N is a candidate when the tracker samples the image on frame N+1,
   meaning the next frame it processes. A failed presence check drops that
   crop, so the palm detector runs on the next frame when the tracker is
   short of candidates.

For example, if the fitted rectangle spans 60 px across the hand and 90 px
along it, its fitted height is 90 px. The tracker shifts its center 9 px
toward the fingers and saves a rotated 180 × 180 px crop.

For each accepted hand, `landmark_input_rect` reports the region actually
sampled on the current frame, `landmark_input_source` reports where that crop
came from, and `rect_from_landmarks` reports the square computed for the
next frame. [Result fields](../src/hand.rs#L49) · [Crop handoff](../src/hand.rs#L170)
