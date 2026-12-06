//! Runs landmark inference in selected crops and tracks hand regions across RGB frames.
//!
//! Ports the liberated MediaPipe tracker to Rust with borrowed RGB frames
//! and state owned by each tracker.

use std::f32::consts::FRAC_PI_2;
use std::path::Path;

use crate::detection;
use crate::preprocess::{Border, Region, RgbImage, crop};
pub use crate::roi::TrackingRect as HandRect;
use crate::roi::{merge_regions, normalize_radians, rotation_between};
use crate::tflite::{Model, Runtime};

const PALM_SIDE: usize = 192;
const LANDMARK_SIDE: usize = 224;
const LANDMARK_COUNT: usize = 21;
const PALM_MODEL: &str = "mediapipe/modules/palm_detection/palm_detection_full.tflite";
const LANDMARK_MODEL: &str = "mediapipe/modules/hand_landmark/hand_landmark_full.tflite";
const DEFAULT_PALM_DETECTION_CONFIDENCE_THRESHOLD: f32 = 0.5;
const DEFAULT_HAND_PRESENCE_CONFIDENCE_THRESHOLD: f32 = 0.5;

/// The top handedness label from the landmark model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handedness {
    Left,
    Right,
}

/// Viewport and object landmarks from one accepted hand, plus their model confidences.
pub struct Hand {
    pub viewport_landmarks: [[f32; 3]; LANDMARK_COUNT],
    pub object_landmarks: [[f32; 3]; LANDMARK_COUNT],
    pub presence_score: f32,
    pub handedness: Handedness,
    pub handedness_score: f32,

    /// The rotated crop rectangle for the image region fed to landmark inference on this frame.
    pub landmark_input_rect: HandRect,

    /// The rectangle derived from this frame's landmarks for tracking on the next frame.
    pub rect_from_landmarks: HandRect,
}

/// Palm detector information for the current frame's surviving boxes.
pub struct PalmDetection {
    /// Confidence reported by the palm detector.
    pub score: f32,

    /// All seven palm keypoints as normalized image coordinates, in the same space as viewport landmark X and Y.
    pub viewport_keypoints: [[f32; 2]; 7],

    /// The axis-aligned palm detector box.
    pub detected: HandRect,

    /// The palm detector box rotated using the detected palm keypoints.
    pub oriented: HandRect,

    /// The shifted and enlarged palm rectangle considered as a candidate for landmark inference.
    pub expanded: HandRect,
}

/// Accepted hands and diagnostic boxes from any detector pass.
pub struct FrameResult {
    pub hands: Vec<Hand>,
    pub palm_detections: Vec<PalmDetection>,
}

/// Owns the two hand models and the regions retained from previous landmarks.
pub struct Tracker {
    max_hands: usize,
    detector: Model,
    landmarks: LandmarkModel,
    anchors: Vec<[f32; 2]>,
    previous: Vec<HandRect>,
}

impl Tracker {
    /// Opens the full palm and landmark models beneath the specified asset root.
    pub fn new(runtime: &Runtime, assets: &Path, max_hands: usize) -> Result<Self, String> {
        Ok(Self {
            max_hands,
            detector: runtime.open(&assets.join(PALM_MODEL), 1, false)?,
            landmarks: LandmarkModel::new(runtime, assets)?,
            anchors: detection::anchor_centers(PALM_SIDE),
            previous: Vec::new(),
        })
    }

    /// Tracks hands with a minimum confidence of 0.5 for palm detections and hand presence.
    pub fn process(&mut self, image: &RgbImage<'_>) -> Result<FrameResult, String> {
        self.process_with_given_thresholds(
            image,
            DEFAULT_PALM_DETECTION_CONFIDENCE_THRESHOLD,
            DEFAULT_HAND_PRESENCE_CONFIDENCE_THRESHOLD,
        )
    }

    /// Tracks hands using the supplied confidence thresholds for this frame.
    ///
    /// Both thresholds must be between 0 and 1 inclusive. The palm threshold filters
    /// new detections when the detector runs. The presence threshold determines which
    /// landmark results become hands and supply tracking regions for the next frame.
    pub fn process_with_given_thresholds(
        &mut self,
        image: &RgbImage<'_>,
        palm_detection_confidence_threshold: f32,
        hand_presence_confidence_threshold: f32,
    ) -> Result<FrameResult, String> {
        if !(0.0..=1.0).contains(&palm_detection_confidence_threshold) {
            return Err(
                "palm_detection_confidence_threshold must be between zero and one".to_owned(),
            );
        }
        validate_presence_threshold(hand_presence_confidence_threshold)?;
        let dimensions = image.size().map(|side| side as f32);
        let palm_detections = if self.previous.len() < self.max_hands {
            self.detect(image, dimensions, palm_detection_confidence_threshold)?
        } else {
            Vec::new()
        };
        let candidates = merge_regions(
            palm_detections.iter().map(|palm| palm.expanded),
            &self.previous,
        );
        let mut hands = Vec::new();
        for region in candidates {
            if let Some(hand) = self.landmarks.infer_crop(
                image,
                region,
                dimensions,
                hand_presence_confidence_threshold,
            )? {
                hands.push(hand);
            }
        }
        self.previous.clear();
        self.previous
            .extend(hands.iter().map(|hand| hand.rect_from_landmarks));
        Ok(FrameResult {
            hands,
            palm_detections,
        })
    }

    /// Projects weighted palm detections out of the letterboxed image.
    fn detect(
        &mut self,
        image: &RgbImage<'_>,
        dimensions: [f32; 2],
        palm_detection_confidence_threshold: f32,
    ) -> Result<Vec<PalmDetection>, String> {
        let shape = [PALM_SIDE; 2];
        let (region, padding) = Region::full(image).letterboxed(shape);
        let input = crop(image, region, shape, Border::Zero, [0.0, 1.0])?;
        let outputs = self.detector.invoke(&input)?;
        let detections = detection::decode::<7>(
            &outputs,
            &self.anchors,
            PALM_SIDE as f32,
            palm_detection_confidence_threshold,
        )?;
        let [width, height] = padding.map(|value| 1.0 - 2.0 * value);
        let unpad = |[x, y]: [f32; 2]| [(x - padding[0]) / width, (y - padding[1]) / height];
        Ok(detection::suppress(detections, self.max_hands)
            .into_iter()
            .map(|detection| {
                let mut bounds = detection.bounds;
                bounds.min = unpad(bounds.min);
                bounds.size = [bounds.size[0] / width, bounds.size[1] / height];
                let viewport_keypoints = detection.keypoints.map(unpad);
                let axes = [viewport_keypoints[0], viewport_keypoints[2]];
                let oriented = HandRect::aligned(bounds, axes, dimensions, FRAC_PI_2);
                let detected = HandRect {
                    rotation_radians: 0.0,
                    ..oriented
                };
                let expanded = oriented.expanded(dimensions, 2.6, -0.5);
                PalmDetection {
                    score: detection.score,
                    viewport_keypoints,
                    detected,
                    oriented,
                    expanded,
                }
            })
            .collect())
    }
}

/// Runs the hand landmark model over a selected crop, with no palm detector or tracking history.
pub struct LandmarkModel {
    model: Model,
}

impl LandmarkModel {
    /// Opens the hand landmark model beneath the supplied asset root.
    pub fn new(runtime: &Runtime, assets: &Path) -> Result<Self, String> {
        Ok(Self {
            model: runtime.open(&assets.join(LANDMARK_MODEL), 1, false)?,
        })
    }

    /// Runs the tracker's landmark pass on a caller-selected crop.
    ///
    /// The crop must be a rectangle in source-image pixels, expressed as an image-normalized
    /// `HandRect`. The landmark pass pads it to the model's square input aspect, samples the
    /// RGB image, and reports the actual sampled rectangle.
    /// Returns `Ok(None)` when the model's presence score is below the threshold in `[0, 1]`.
    pub fn infer_from_convex_quadrilateral(
        &mut self,
        image: &RgbImage<'_>,
        region: HandRect,
        hand_presence_confidence_threshold: f32,
    ) -> Result<Option<Hand>, String> {
        validate_presence_threshold(hand_presence_confidence_threshold)?;
        self.infer_crop(
            image,
            region,
            image.size().map(|side| side as f32),
            hand_presence_confidence_threshold,
        )
    }

    /// Samples the crop, decodes the model outputs, and derives the rectangle for continued tracking.
    fn infer_crop(
        &mut self,
        image: &RgbImage<'_>,
        region: HandRect,
        dimensions: [f32; 2],
        hand_presence_confidence_threshold: f32,
    ) -> Result<Option<Hand>, String> {
        let shape = [LANDMARK_SIDE; 2];
        let (pixels, padding) = region.in_pixels(dimensions).letterboxed(shape);
        let input = crop(image, pixels, shape, Border::Replicate, [0.0, 1.0])?;
        let outputs = self.model.invoke(&input)?;
        let [viewport, presence, handedness, object] = outputs.as_slice() else {
            return Err("expected four hand landmark output tensors".to_owned());
        };
        let [presence_score] = presence.as_slice() else {
            return Err("expected one hand presence score".to_owned());
        };
        let [left_score] = handedness.as_slice() else {
            return Err("expected one hand handedness score".to_owned());
        };
        if *presence_score < hand_presence_confidence_threshold {
            return Ok(None);
        }
        let (handedness, handedness_score) = if *left_score >= 0.5 {
            (Handedness::Left, *left_score)
        } else {
            (Handedness::Right, 1.0 - left_score)
        };

        let [width, height] = padding.map(|value| 1.0 - 2.0 * value);
        let mut viewport_landmarks = read_points(viewport)?;
        for point in &mut viewport_landmarks {
            let [x, y, z] = point.map(|value| value / LANDMARK_SIDE as f32);
            *point = [
                (x - padding[0]) / width,
                (y - padding[1]) / height,
                z / 0.4 / width,
            ];
        }
        region.project_landmarks(&mut viewport_landmarks);

        let (sin, cos) = region.rotation_radians.sin_cos();
        let object_landmarks =
            read_points(object)?.map(|[x, y, z]| [cos * x - sin * y, sin * x + cos * y, z]);
        let rect_from_landmarks =
            landmark_rect(&viewport_landmarks, dimensions).expanded(dimensions, 2.0, -0.1);
        let [image_width, image_height] = dimensions;
        let landmark_input_rect = HandRect {
            center: [pixels.center[0] / image_width, pixels.center[1] / image_height],
            size: [pixels.size[0] / image_width, pixels.size[1] / image_height],
            rotation_radians: pixels.rotation_radians,
        };
        Ok(Some(Hand {
            viewport_landmarks,
            object_landmarks,
            presence_score: *presence_score,
            handedness,
            handedness_score,
            landmark_input_rect,
            rect_from_landmarks,
        }))
    }
}

/// Checks the presence threshold before running any model.
fn validate_presence_threshold(threshold: f32) -> Result<(), String> {
    if !(0.0..=1.0).contains(&threshold) {
        return Err("hand_presence_confidence_threshold must be between zero and one".to_owned());
    }
    Ok(())
}

/// Interprets a model output as 21 XYZ landmarks.
fn read_points(values: &[f32]) -> Result<[[f32; 3]; LANDMARK_COUNT], &'static str> {
    let (points, remainder) = values.as_chunks::<3>();
    if !remainder.is_empty() {
        return Err("hand output tensor contains a partial XYZ point");
    }
    points.try_into().map_err(|_| "expected 21 hand landmarks")
}

/// Fits an oriented rectangle around the wrist and lower finger joints.
fn landmark_rect(points: &[[f32; 3]; LANDMARK_COUNT], dimensions: [f32; 2]) -> HandRect {
    let [width, height] = dimensions;
    let wrist = [points[0][0], points[0][1]];
    let finger_center = std::array::from_fn(|axis| {
        ((points[5][axis] + points[13][axis]) * 0.5 + points[9][axis]) * 0.5
    });
    let rotation = rotation_between(wrist, finger_center, dimensions, FRAC_PI_2);
    let partial =
        [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18].map(|index| [points[index][0], points[index][1]]);
    let (min, max) = point_bounds(&partial);
    let center = [(max[0] + min[0]) * 0.5, (max[1] + min[1]) * 0.5];
    let (sin, cos) = normalize_radians(-rotation).sin_cos();
    let rotated = partial.map(|[x, y]| {
        let (x, y) = ((x - center[0]) * width, (y - center[1]) * height);
        [x * cos - y * sin, x * sin + y * cos]
    });
    let (min, max) = point_bounds(&rotated);
    let (x, y) = ((max[0] + min[0]) * 0.5, (max[1] + min[1]) * 0.5);
    let (sin, cos) = rotation.sin_cos();
    HandRect {
        center: [
            (x * cos - y * sin + width * center[0]) / width,
            (x * sin + y * cos + height * center[1]) / height,
        ],
        size: [(max[0] - min[0]) / width, (max[1] - min[1]) / height],
        rotation_radians: rotation,
    }
}

/// Computes the native hand fitting extrema for selected points.
fn point_bounds(points: &[[f32; 2]]) -> ([f32; 2], [f32; 2]) {
    let mut min = [f32::MAX; 2];
    // Preserve the native fit's positive lower bound for a maximum.
    let mut max = [f32::MIN_POSITIVE; 2];
    for point in points {
        for axis in 0..2 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    (min, max)
}
