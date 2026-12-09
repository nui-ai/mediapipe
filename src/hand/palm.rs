//! Detects palms in a single RGB frame and prepares hand crops for landmark inference.

use std::f32::consts::FRAC_PI_2;
use std::num::NonZeroUsize;
use std::path::Path;

use super::HandRect;
use crate::detection;
use crate::preprocess::{Border, Region, RgbImage, crop};
use crate::tflite::{Model, Runtime};

const PALM_SIDE: usize = 192;
const PALM_MODEL: &str = "mediapipe/modules/palm_detection/palm_detection_full.tflite";

/// One palm detection after merging overlapping boxes, in coordinates normalized to the source image.
/// The rectangles can extend beyond the image edges.
#[derive(Debug)]
pub struct PalmDetection {
    /// Confidence reported by the palm detector.
    pub score: f32,

    /// The seven palm keypoints in the same image coordinates as viewport landmark X and Y.
    pub viewport_keypoints: [[f32; 2]; 7],

    /// The axis-aligned palm detector box.
    pub detected: HandRect,

    /// The palm detector box rotated using the detected palm keypoints.
    pub oriented: HandRect,

    /// The shifted, enlarged hand crop candidate, square in source-image pixels.
    ///
    /// Pass this rectangle and the same source image to
    /// [`LandmarkModel::infer_from_convex_quadrilateral`](super::LandmarkModel::infer_from_convex_quadrilateral).
    pub expanded: HandRect,
}

/// Detects palms independently in each supplied frame using one loaded model.
pub struct PalmDetector {
    model: Model,
    /// Anchor centers in detector tensor order.
    anchors: Vec<[f32; 2]>,
}

impl PalmDetector {
    /// Opens the bundled palm model with the linked TensorFlow Lite runtime.
    #[cfg(feature = "bundled-runtime")]
    pub fn new() -> Result<Self, String> {
        Self::with_runtime(&Runtime::linked(), crate::tflite::bundled_model_root())
    }

    /// Opens the palm model from a caller-selected asset root and TensorFlow Lite runtime.
    pub fn with_runtime(runtime: &Runtime, assets: &Path) -> Result<Self, String> {
        Ok(Self {
            model: runtime.open(&assets.join(PALM_MODEL), 1, false)?,
            anchors: detection::anchor_centers(PALM_SIDE),
        })
    }

    /// Detects palms in the full decoded RGB8 image and returns their rectangles and keypoints.
    ///
    /// Supply the source image at its original size. Each call runs the loaded
    /// detector and handles input resizing, padding, and normalization. The palm
    /// confidence threshold must be in `[0, 1]`. Results are ordered by descending
    /// confidence after merging overlapping detections and capped at
    /// `max_detections`. An image with no detections meeting the threshold returns
    /// an empty vector.
    ///
    /// With `max_detections` set to one, pass the returned
    /// [`PalmDetection::expanded`] rectangle and the same image to
    /// [`LandmarkModel::infer_from_convex_quadrilateral`](super::LandmarkModel::infer_from_convex_quadrilateral).
    /// The landmark result matches a fresh [`Tracker`](super::Tracker) configured
    /// for one hand when both routes use the same image, models, and thresholds.
    /// With several detections, the tracker can filter overlapping expanded crops
    /// before landmark inference, even on its first frame.
    pub fn detect(
        &mut self,
        image: &RgbImage<'_>,
        palm_detection_confidence_threshold: f32,
        max_detections: NonZeroUsize,
    ) -> Result<Vec<PalmDetection>, String> {
        validate_palm_detection_threshold(palm_detection_confidence_threshold)?;
        let dimensions = image.size().map(|side| side as f32);
        let shape = [PALM_SIDE; 2];
        let (region, padding) = Region::full(image).letterboxed(shape);
        let input = crop(image, region, shape, Border::Zero, [0.0, 1.0])?;
        let outputs = self.model.invoke(&input)?;
        let detections = detection::decode::<7>(
            &outputs,
            &self.anchors,
            PALM_SIDE as f32,
            palm_detection_confidence_threshold,
        )?;
        let [width, height] = padding.map(|value| 1.0 - 2.0 * value);
        let unpad = |[x, y]: [f32; 2]| [(x - padding[0]) / width, (y - padding[1]) / height];
        Ok(detection::suppress(detections, max_detections.get())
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

/// Validates the palm threshold for standalone detection and tracking.
pub(super) fn validate_palm_detection_threshold(threshold: f32) -> Result<(), String> {
    if !(0.0..=1.0).contains(&threshold) {
        return Err("palm_detection_confidence_threshold must be between zero and one".to_owned());
    }
    Ok(())
}
