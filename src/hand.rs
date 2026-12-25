//! Detects palms, runs landmark inference in selected crops, and tracks hand regions across RGB frames.
//!
//! Ports the liberated MediaPipe tracker to Rust with borrowed RGB frames
//! and state owned by each tracker.

mod palm;
mod palm_shape;
pub use palm_shape::PalmShape;
#[cfg(feature = "fine-tuning")]
pub mod fine_tuning;

use palm::validate_palm_detection_threshold;
pub use palm::{PalmDetection, PalmDetector};
use std::f32::consts::FRAC_PI_2;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
#[cfg(feature = "fine-tuning")]
use std::time::{Duration, Instant};

use crate::preprocess::{Border, Region, RgbImage, crop};
pub use crate::roi::TrackingRect as HandRect;
use crate::roi::{merge_regions, normalize_radians, rotation_between};
use crate::tflite::{Model, Runtime};

const LANDMARK_SIDE: usize = 224;
const LANDMARK_COUNT: usize = 21;
const LANDMARK_MODEL: &str = "mediapipe/modules/hand_landmark/hand_landmark_full.tflite";
const DEFAULT_PALM_DETECTION_CONFIDENCE_THRESHOLD: f32 = 0.5;
const DEFAULT_HAND_PRESENCE_CONFIDENCE_THRESHOLD: f32 = 0.5;

/// The top handedness label from the landmark model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handedness {
    Left,
    Right,
}

/// Identifies where the crop fed to landmark inference came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LandmarkInputSource {
    /// The expanded crop of the palm at this index in [`FrameResult::palm_detections`].
    PalmDetection { detection_index: usize },
    /// The tracking rectangle of the hand at this index in [`FrameResult::hands`] from the
    /// previous successful tracker call.
    Tracking { previous_hand_index: usize },
    /// A rectangle passed to [`LandmarkModel::infer_from_convex_quadrilateral`].
    CallerProvided,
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

    /// The source of the crop that survived region selection and reached landmark inference.
    pub landmark_input_source: LandmarkInputSource,

    /// The rectangle derived from this frame's landmarks for tracking on the next frame.
    pub rect_from_landmarks: HandRect,
}

/// Landmark results and palm detections for one processed frame.
pub struct FrameResult {
    /// Hands whose landmark results met the hand presence threshold.
    pub hands: Vec<Hand>,
    /// Empty when the tracker skips palm detection or no palms meet the palm threshold.
    pub palm_detections: Vec<PalmDetection>,
    /// Whether the palm detector ran on this frame, even if it found no palms.
    pub palm_detection_ran: bool,
}

/// Tracks hands across frames while keeping the palm and landmark models loaded.
///
/// Reuse the tracker for frames from the same stream. Each successful call updates
/// the tracking rectangles that the next frame can use.
pub struct Tracker {
    max_hands: usize,
    detector: PalmDetector,
    landmarks: LandmarkModel,
    previous: Vec<HandRect>,
}

impl Tracker {
    /// Loads both models from the asset root and starts with an empty set of tracking rectangles.
    ///
    /// `max_hands` caps the results from a palm detector pass. It also sets how many
    /// tracking rectangles the tracker needs before it can skip palm detection.
    pub fn new(runtime: &Runtime, assets: &Path, max_hands: usize) -> Result<Self, String> {
        Self::with_landmark_model(runtime, assets, max_hands, LandmarkModel::new(runtime, assets)?)
    }

    /// Starts a fresh tracker with a supplied landmark interpreter and the palm detector from the asset root.
    /// Cloning the supplied model lets another caller reuse the same interpreter.
    pub fn with_landmark_model(
        runtime: &Runtime, assets: &Path, max_hands: usize, landmarks: LandmarkModel,
    ) -> Result<Self, String> {
        Ok(Self {
            max_hands,
            detector: PalmDetector::with_runtime(runtime, assets)?,
            landmarks,
            previous: Vec::new(),
        })
    }

    /// Installs the next landmark interpreter and clears the tracking rectangles made by the preceding model.
    pub fn set_landmark_model(&mut self, landmarks: LandmarkModel) {
        self.landmarks = landmarks;
        self.previous.clear();
    }

    /// Tracks hands with a minimum confidence of 0.5 for palm detections and hand presence.
    ///
    /// Uses the loaded models and region selection described by
    /// [`Self::process_with_given_thresholds`].
    pub fn process(&mut self, image: &RgbImage<'_>) -> Result<FrameResult, String> {
        self.process_with_given_thresholds(
            image,
            DEFAULT_PALM_DETECTION_CONFIDENCE_THRESHOLD,
            DEFAULT_HAND_PRESENCE_CONFIDENCE_THRESHOLD,
        )
    }

    /// Tracks hands in one frame using the supplied thresholds and any existing tracking rectangles.
    ///
    /// The tracker runs palm detection when it has fewer tracking rectangles than
    /// `max_hands`. It filters overlaps among expanded palm crops and tracking
    /// rectangles before landmark inference, giving tracking rectangles priority.
    /// This can drop overlapping palm crops on the first frame as well. See
    /// [`PalmDetector::detect`] for standalone first-frame parity.
    ///
    /// Both thresholds must be in `[0, 1]`. The palm threshold filters detections
    /// when the detector runs. The presence threshold determines which landmark
    /// results become hands and supply tracking rectangles for the next frame.
    /// If a frame skips palm detection and presence falls below the threshold
    /// for a tracked hand, the tracker runs palm detection on the next frame.
    pub fn process_with_given_thresholds(
        &mut self,
        image: &RgbImage<'_>,
        palm_detection_confidence_threshold: f32,
        hand_presence_confidence_threshold: f32,
    ) -> Result<FrameResult, String> {
        validate_palm_detection_threshold(palm_detection_confidence_threshold)?;
        validate_presence_threshold(hand_presence_confidence_threshold)?;
        let detection_limit =
            NonZeroUsize::new(self.max_hands).filter(|limit| self.previous.len() < limit.get());
        let palm_detections = if let Some(limit) = detection_limit {
            self.detector
                .detect(image, palm_detection_confidence_threshold, limit)?
        } else {
            Vec::new()
        };
        let detected = palm_detections
            .iter()
            .enumerate()
            .map(|(detection_index, palm)| {
                (
                    palm.expanded,
                    LandmarkInputSource::PalmDetection { detection_index },
                )
            });
        let tracked = self.previous.iter().copied().enumerate().map(|(index, rect)| {
            (rect, LandmarkInputSource::Tracking { previous_hand_index: index })
        });
        let candidates = merge_regions(detected.chain(tracked), |(rect, _)| *rect);
        let mut hands = Vec::new();
        for (region, source) in candidates {
            if let Some(hand) = self.landmarks.infer_crop(
                image,
                region,
                source,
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
            palm_detection_ran: detection_limit.is_some(),
        })
    }
}

/// Runs landmark inference on caller-selected crops. Clones share one interpreter and serialize its invocations.
#[derive(Clone)]
pub struct LandmarkModel {
    model: Arc<Mutex<Model>>,
}

/// Elapsed crop sampling and inference times for one selected hand rectangle.
#[cfg(feature = "fine-tuning")]
pub struct LandmarkInferenceTimings {
    /// Time spent sampling and normalizing the pixels into the model's input tensor.
    pub cropping: Duration,
    /// Time spent running the model, decoding its outputs, and projecting the landmarks.
    pub inference: Duration,
}

/// A sampled hand-model input with the geometry needed to project its landmarks.
pub struct LandmarkCrop {
    input: Vec<f32>,
    region: HandRect,
    dimensions: [f32; 2],
    pixels: Region,
    padding: [f32; 2],
}

impl LandmarkCrop {
    /// Samples the rotated rectangle from a decoded RGB image into the model's square RGB input.
    pub fn sample(image: &RgbImage<'_>, region: HandRect) -> Result<Self, String> {
        let dimensions = image.size().map(|side| side as f32);
        let shape = [LANDMARK_SIDE; 2];
        let (pixels, padding) = region.in_pixels(dimensions).letterboxed(shape);
        let input = crop(image, pixels, shape, Border::Replicate, [0.0, 1.0])?;
        Ok(Self {
            input,
            region,
            dimensions,
            pixels,
            padding,
        })
    }

    /// Returns the heap capacity of the sampled input in bytes.
    pub fn input_allocation_bytes(&self) -> usize {
        self.input.capacity() * std::mem::size_of::<f32>()
    }
}

impl LandmarkModel {
    /// Returns the production landmark model file that the asset-root constructor opens.
    pub fn asset_path(assets: &Path) -> PathBuf {
        assets.join(LANDMARK_MODEL)
    }

    /// Loads the hand landmark model from the asset root for reuse across calls.
    pub fn new(runtime: &Runtime, assets: &Path) -> Result<Self, String> {
        Ok(Self {
            model: Arc::new(Mutex::new(runtime.open(&Self::asset_path(assets), 1, false)?)),
        })
    }

    /// Opens a complete hand-landmark TFLite model from its serialized bytes and checks its tensor signature.
    pub fn from_tflite_bytes(runtime: &Runtime, model: Vec<u8>) -> Result<Self, String> {
        let model = runtime.open_bytes(model, 1)?;
        model.validate_io_lengths(LANDMARK_SIDE * LANDMARK_SIDE * 3, &[LANDMARK_COUNT * 3, 1, 1, LANDMARK_COUNT * 3])?;
        Ok(Self { model: Arc::new(Mutex::new(model)) })
    }

    /// Runs the same landmark stage as [`Tracker`] on a caller-selected crop.
    ///
    /// Supply the full decoded RGB8 image and a rotated rectangle encoded as a
    /// [`HandRect`], with its center and size normalized to the image dimensions.
    /// To use a palm detection, pass its [`PalmDetection::expanded`] rectangle
    /// and the image used to detect it. This method pads the crop to a square in
    /// source-image pixels and reports the sampled rectangle in
    /// [`Hand::landmark_input_rect`] with [`LandmarkInputSource::CallerProvided`].
    ///
    /// The hand presence threshold must be in `[0, 1]`. A result with a lower
    /// presence score returns `Ok(None)`.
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
            LandmarkInputSource::CallerProvided,
            hand_presence_confidence_threshold,
        )
    }

    /// Runs a caller's prepared crop and projects its landmarks using the original image geometry.
    pub fn infer_from_prepared_crop(
        &mut self,
        crop: &LandmarkCrop,
        hand_presence_confidence_threshold: f32,
    ) -> Result<Option<Hand>, String> {
        validate_presence_threshold(hand_presence_confidence_threshold)?;
        self.infer_prepared(
            crop,
            LandmarkInputSource::CallerProvided,
            hand_presence_confidence_threshold,
        )
    }

    /// Runs the caller-selected crop while measuring sampling and inference separately.
    #[cfg(feature = "fine-tuning")]
    pub fn infer_from_convex_quadrilateral_with_timing(
        &mut self,
        image: &RgbImage<'_>,
        region: HandRect,
        hand_presence_confidence_threshold: f32,
    ) -> Result<(Option<Hand>, LandmarkInferenceTimings), String> {
        validate_presence_threshold(hand_presence_confidence_threshold)?;
        let started = Instant::now();
        let crop = LandmarkCrop::sample(image, region)?;
        let cropped = Instant::now();
        let hand = self.infer_prepared(
            &crop,
            LandmarkInputSource::CallerProvided,
            hand_presence_confidence_threshold,
        )?;
        Ok((
            hand,
            LandmarkInferenceTimings {
                cropping: cropped.duration_since(started),
                inference: cropped.elapsed(),
            },
        ))
    }

    /// Samples the crop, decodes the model outputs, and derives the rectangle for continued tracking.
    fn infer_crop(
        &mut self,
        image: &RgbImage<'_>,
        region: HandRect,
        landmark_input_source: LandmarkInputSource,
        hand_presence_confidence_threshold: f32,
    ) -> Result<Option<Hand>, String> {
        let crop = LandmarkCrop::sample(image, region)?;
        self.infer_prepared(
            &crop,
            landmark_input_source,
            hand_presence_confidence_threshold,
        )
    }

    /// Invokes the model and applies the prepared crop's viewport and metric transforms.
    fn infer_prepared(
        &mut self,
        crop: &LandmarkCrop,
        landmark_input_source: LandmarkInputSource,
        hand_presence_confidence_threshold: f32,
    ) -> Result<Option<Hand>, String> {
        let LandmarkCrop {
            input,
            region,
            dimensions,
            pixels,
            padding,
        } = crop;
        let outputs = self.model.lock().map_err(|_| "hand landmark interpreter is poisoned".to_owned())?.invoke(input)?;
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
            landmark_rect(&viewport_landmarks, *dimensions).expanded(*dimensions, 2.0, -0.1);
        let [image_width, image_height] = *dimensions;
        let landmark_input_rect = HandRect {
            center: [
                pixels.center[0] / image_width,
                pixels.center[1] / image_height,
            ],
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
            landmark_input_source,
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

/// Finds the per-axis extrema used to fit the hand rectangle.
fn point_bounds(points: &[[f32; 2]]) -> ([f32; 2], [f32; 2]) {
    let mut min = [f32::MAX; 2];
    // The C++ reference starts each maximum at the smallest positive normal float.
    let mut max = [f32::MIN_POSITIVE; 2];
    for point in points {
        for axis in 0..2 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    (min, max)
}
