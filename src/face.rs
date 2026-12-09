//! Tracks base or attention face landmarks across ordered RGB frames.
//!
//! Ports the liberated MediaPipe tracker to Rust with borrowed RGB frames
//! and state owned by each tracker.

use std::path::Path;

use crate::detection::{self, Bounds};
use crate::face_landmarks;
use crate::preprocess::{Border, Region, RgbImage, crop};
pub use crate::roi::TrackingRect as FaceRect;
use crate::roi::merge_regions;
use crate::tflite::{Model, Runtime};

const DETECTOR_SIDE: usize = 128;
const DETECTOR_MODEL: &str = "mediapipe/modules/face_detection/face_detection_short_range.tflite";
const BASE_MODEL: &str = "mediapipe/modules/face_landmark/face_landmark.tflite";
const ATTENTION_MODEL: &str = "mediapipe/modules/face_landmark/face_landmark_with_attention.tflite";

/// Configures detection, per-frame ROI reuse, and the landmark model.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub max_faces: usize,
    pub use_previous_landmarks: bool,
    pub with_attention: bool,
    pub face_detection_confidence_threshold: f32,
    pub face_presence_confidence_threshold: f32,
    pub xnnpack_num_threads: i32,
}

/// Accepted landmarks and the region they predict for the following frame.
pub struct Face {
    pub landmarks: Vec<[f32; 3]>,
    pub presence_score: f32,
    pub rect_from_landmarks: FaceRect,
}

/// Faces returned from a single image and whether it needed a fresh detection pass.
pub struct FrameResult {
    pub faces: Vec<Face>,
    pub face_detector_ran: bool,
}

/// Owns the face detector, landmark model, and retained landmark regions.
pub struct Tracker {
    options: Options,
    detector: Model,
    landmarks: Model,
    anchors: Vec<[f32; 2]>,
    previous: Vec<FaceRect>,
}

impl Tracker {
    /// Opens the two models relative to the MediaPipe runtime asset root.
    pub fn new(runtime: &Runtime, assets: &Path, options: Options) -> Result<Self, String> {
        if options.max_faces == 0 {
            return Err("max_faces must be positive".to_owned());
        }
        if !(0.0..=1.0).contains(&options.face_detection_confidence_threshold) {
            return Err(
                "face_detection_confidence_threshold must be between zero and one".to_owned(),
            );
        }
        if !(0.0..=1.0).contains(&options.face_presence_confidence_threshold) {
            return Err(
                "face_presence_confidence_threshold must be between zero and one".to_owned(),
            );
        }
        let landmarks_path = if options.with_attention {
            ATTENTION_MODEL
        } else {
            BASE_MODEL
        };
        let detector = runtime.open(
            &assets.join(DETECTOR_MODEL),
            options.xnnpack_num_threads,
            false,
        )?;
        let landmarks = runtime.open(
            &assets.join(landmarks_path),
            options.xnnpack_num_threads,
            options.with_attention,
        )?;
        Ok(Self {
            options,
            detector,
            landmarks,
            anchors: detection::anchor_centers(DETECTOR_SIDE),
            previous: Vec::new(),
        })
    }

    /// Runs detection as needed, then replaces the retained regions with accepted landmark fits.
    pub fn process(&mut self, image: &RgbImage<'_>) -> Result<FrameResult, String> {
        let dimensions = image.size().map(|side| side as f32);
        let face_detector_ran =
            !self.options.use_previous_landmarks || self.previous.len() < self.options.max_faces;
        let detected = if face_detector_ran {
            self.detect(image, dimensions)?
        } else {
            Vec::new()
        };
        let regions = merge_regions(
            detected.into_iter().chain(self.previous.iter().copied()),
            |region| *region,
        );
        let mut faces = Vec::new();
        for region in regions {
            if let Some(face) = self.infer(image, region, dimensions)? {
                faces.push(face);
            }
        }
        self.previous.clear();
        if self.options.use_previous_landmarks {
            self.previous
                .extend(faces.iter().map(|face| face.rect_from_landmarks));
        }
        Ok(FrameResult {
            faces,
            face_detector_ran,
        })
    }

    /// Discards retained regions before processing a new sequence.
    pub fn reset(&mut self) {
        self.previous.clear();
    }

    /// Runs the short-range detector on the letterboxed image and projects face crops.
    fn detect(
        &mut self,
        image: &RgbImage<'_>,
        dimensions: [f32; 2],
    ) -> Result<Vec<FaceRect>, String> {
        let shape = [DETECTOR_SIDE; 2];
        let region = Region::full(image).padded(shape);
        let input = crop(image, region, shape, Border::Zero, [-1.0, 1.0])?;
        let outputs = self.detector.invoke(&input)?;
        let detections = detection::decode::<6>(
            &outputs,
            &self.anchors,
            DETECTOR_SIDE as f32,
            self.options.face_detection_confidence_threshold,
        )?;
        let [width, height] = dimensions;
        let scale = [
            region.size[0] * (1.0 / width),
            region.size[1] * (1.0 / height),
        ];
        let offset = [
            (-0.5 * region.size[0] + region.center[0]) * (1.0 / width),
            (-0.5 * region.size[1] + region.center[1]) * (1.0 / height),
        ];
        let project = |[x, y]: [f32; 2]| [x * scale[0] + offset[0], y * scale[1] + offset[1]];
        let regions = detection::suppress(detections, self.options.max_faces)
            .into_iter()
            .map(|detection| {
                let bounds = Bounds::from_corners(
                    project(detection.bounds.min),
                    project(detection.bounds.max()),
                );
                let eyes = [
                    project(detection.keypoints[0]),
                    project(detection.keypoints[1]),
                ];
                FaceRect::aligned(bounds, eyes, dimensions, 0.0).expanded(dimensions, 1.5, 0.0)
            })
            .collect();
        Ok(regions)
    }

    /// Infers mesh landmarks and uses the projected points to predict the next region.
    fn infer(
        &mut self,
        image: &RgbImage<'_>,
        region: FaceRect,
        dimensions: [f32; 2],
    ) -> Result<Option<Face>, String> {
        let input = crop(
            image,
            region.in_pixels(dimensions),
            [face_landmarks::INPUT_SIDE; 2],
            Border::Replicate,
            [0.0, 1.0],
        )?;
        let outputs = self.landmarks.invoke(&input)?;
        let Some(mut result) = face_landmarks::decode(
            &outputs,
            self.options.with_attention,
            self.options.face_presence_confidence_threshold,
        )?
        else {
            return Ok(None);
        };
        region.project_landmarks(&mut result.landmarks);
        let mut min = [f32::MAX; 2];
        let mut max = [f32::MIN; 2];
        for point in &result.landmarks {
            for axis in 0..2 {
                min[axis] = min[axis].min(point[axis]);
                max[axis] = max[axis].max(point[axis]);
            }
        }
        let bounds = Bounds::from_corners(min, max);
        let eyes = [33, 263].map(|i| [result.landmarks[i][0], result.landmarks[i][1]]);
        let rect_from_landmarks =
            FaceRect::aligned(bounds, eyes, dimensions, 0.0).expanded(dimensions, 1.5, 0.0);
        Ok(Some(Face {
            landmarks: result.landmarks,
            presence_score: result.presence_score,
            rect_from_landmarks,
        }))
    }
}
