//! Converts tracker outputs into the same data layout for comparison and recording.

use nui_mediapipe::{face, hand};
use serde::Serialize;

use super::{reference_face, reference_hand, result_slice};

/// A rectangle in normalized image coordinates, with rotation in radians.
#[derive(Serialize)]
struct Rect {
    center: [f32; 2],
    size: [f32; 2],
    rotation_radians: f32,
}

impl Rect {
    fn from_values(x: f32, y: f32, width: f32, height: f32, rotation: f32) -> Self {
        Self {
            center: [x, y],
            size: [width, height],
            rotation_radians: rotation,
        }
    }

    fn values(&self) -> [f32; 5] {
        let [x, y] = self.center;
        let [width, height] = self.size;
        [x, y, width, height, self.rotation_radians]
    }
}

impl From<face::FaceRect> for Rect {
    fn from(rect: face::FaceRect) -> Self {
        Self {
            center: rect.center,
            size: rect.size,
            rotation_radians: rect.rotation_radians,
        }
    }
}

impl From<&reference_hand::RectValuesC> for Rect {
    fn from(rect: &reference_hand::RectValuesC) -> Self {
        Self::from_values(
            rect.x_center,
            rect.y_center,
            rect.width,
            rect.height,
            rect.rotation,
        )
    }
}

#[derive(Serialize)]
struct Face {
    landmarks: Vec<[f32; 3]>,
    presence_score: f32,
    rect_from_landmarks: Rect,
}

/// Face detections, landmarks, and regions from one processed frame.
#[derive(Serialize)]
pub(super) struct FaceFrame {
    face_detector_ran: bool,
    faces: Vec<Face>,
}

impl FaceFrame {
    /// Copies the native reference results while the ABI allocation is alive.
    pub(super) fn from_native(
        result: &reference_face::FaceTrackingResultC,
    ) -> Result<Self, String> {
        let faces = unsafe { result_slice(result.faces, result.face_count, result)? };
        let faces = faces
            .iter()
            .map(|face| {
                let points = unsafe { result_slice(face.landmarks, face.landmark_count, face)? };
                let rect = &face.rect_from_landmarks;
                Ok(Face {
                    landmarks: points.iter().map(|p| [p.x, p.y, p.z]).collect(),
                    presence_score: face.presence_score,
                    rect_from_landmarks: Rect::from_values(
                        rect.x_center,
                        rect.y_center,
                        rect.width,
                        rect.height,
                        rect.rotation,
                    ),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            face_detector_ran: result.face_detector_ran != 0,
            faces,
        })
    }

    /// Compares faces in returned order when both implementations found the same number.
    pub(super) fn compare(&self, candidate: &Self) -> Differences {
        let mut differences = Differences {
            count_differences: usize::from(self.faces.len() != candidate.faces.len()),
            detector_differences: usize::from(
                self.face_detector_ran != candidate.face_detector_ran,
            ),
            ..Differences::default()
        };
        if differences.count_differences == 0 {
            for (reference, candidate) in self.faces.iter().zip(&candidate.faces) {
                if reference.landmarks.len() == candidate.landmarks.len() {
                    differences.record_landmarks(
                        reference.landmarks.iter().flatten().copied(),
                        candidate.landmarks.iter().flatten().copied(),
                    );
                } else {
                    differences.landmark_count_differences += 1;
                }
                differences.record_metadata(
                    [reference.presence_score]
                        .into_iter()
                        .chain(reference.rect_from_landmarks.values()),
                    [candidate.presence_score]
                        .into_iter()
                        .chain(candidate.rect_from_landmarks.values()),
                );
            }
        }
        differences
    }
}

impl From<face::FrameResult> for FaceFrame {
    fn from(frame: face::FrameResult) -> Self {
        Self {
            face_detector_ran: frame.face_detector_ran,
            faces: frame
                .faces
                .into_iter()
                .map(|face| Face {
                    landmarks: face.landmarks,
                    presence_score: face.presence_score,
                    rect_from_landmarks: face.rect_from_landmarks.into(),
                })
                .collect(),
        }
    }
}

#[derive(Serialize)]
struct Hand {
    viewport_landmarks: [[f32; 3]; reference_hand::NUM_LANDMARKS],
    object_landmarks: [[f32; 3]; reference_hand::NUM_LANDMARKS],
    presence_score: f32,
    handedness_index: i32,
    handedness_score: f32,
}

#[derive(Serialize)]
struct Palm {
    score: f32,
    detected: Rect,
    oriented: Rect,
    expanded: Rect,
}

/// Hand results and palm detector diagnostics from one processed frame.
#[derive(Serialize)]
pub(super) struct HandFrame {
    hands: Vec<Hand>,
    palm_detections: Vec<Palm>,
}

impl HandFrame {
    /// Copies the native reference results while the ABI allocation is alive.
    pub(super) fn from_native(
        result: &reference_hand::HandTrackingResultC,
    ) -> Result<Self, String> {
        let count = result.viewport_landmarkss_count;
        if [
            result.object_landmarkss_count,
            result.classificationss_count,
            result.hand_presence_scores_count,
        ] != [count; 3]
        {
            return Err("inconsistent array sizes in the hand reference ABI".into());
        }
        let viewport = unsafe { result_slice(result.viewport_landmarkss, count, result)? };
        let object = unsafe { result_slice(result.object_landmarkss, count, result)? };
        let presence = unsafe { result_slice(result.hand_presence_scores, count, result)? };
        let handedness = unsafe { result_slice(result.classificationss, count, result)? };
        let hands = (0..count)
            .map(|index| {
                let classification = &handedness[index];
                let labels = unsafe {
                    result_slice(
                        classification.classification,
                        classification.classification_count,
                        classification,
                    )?
                };
                let [label] = labels else {
                    return Err("expected one hand classification".into());
                };
                Ok(Hand {
                    viewport_landmarks: std::array::from_fn(|j| {
                        let p = &viewport[index].landmark[j];
                        [p.x, p.y, p.z]
                    }),
                    object_landmarks: std::array::from_fn(|j| {
                        let p = &object[index].landmark[j];
                        [p.x, p.y, p.z]
                    }),
                    presence_score: presence[index],
                    handedness_index: label.index,
                    handedness_score: label.score,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let palms = unsafe {
            result_slice(
                result.detection_details,
                result.detection_details_count,
                result,
            )?
        };
        let palm_detections = palms
            .iter()
            .map(|palm| {
                if [palm.has_detected, palm.has_oriented, palm.has_expanded] != [1; 3] {
                    return Err("the reference ABI omitted a palm rectangle".into());
                }
                Ok(Palm {
                    score: palm.palm_detection_score,
                    detected: (&palm.detected).into(),
                    oriented: (&palm.oriented).into(),
                    expanded: (&palm.expanded).into(),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            hands,
            palm_detections,
        })
    }

    /// Compares ordered hand results and accounts for the C++ palm diagnostic layout.
    pub(super) fn compare(&self, candidate: &Self) -> Differences {
        let mut differences = Differences {
            count_differences: usize::from(self.hands.len() != candidate.hands.len()),
            detector_differences: usize::from(
                self.palm_detections.len() != candidate.palm_detections.len(),
            ),
            ..Differences::default()
        };
        if differences.count_differences == 0 {
            for (reference, candidate) in self.hands.iter().zip(&candidate.hands) {
                differences.handedness_differences +=
                    usize::from(reference.handedness_index != candidate.handedness_index);
                differences.record_landmarks(
                    reference
                        .viewport_landmarks
                        .iter()
                        .chain(&reference.object_landmarks)
                        .flatten()
                        .copied(),
                    candidate
                        .viewport_landmarks
                        .iter()
                        .chain(&candidate.object_landmarks)
                        .flatten()
                        .copied(),
                );
                differences.record_metadata(
                    [reference.presence_score, reference.handedness_score],
                    [candidate.presence_score, candidate.handedness_score],
                );
            }
        }
        if let Some(last) = candidate.palm_detections.last() {
            for (reference, candidate) in
                self.palm_detections.iter().zip(&candidate.palm_detections)
            {
                // The C++ producer copies the last palm's score and pre-expansion rectangles into each record.
                let delta = differences.max_delta(
                    [reference.score]
                        .into_iter()
                        .chain(reference.detected.values())
                        .chain(reference.oriented.values())
                        .chain(reference.expanded.values()),
                    [last.score]
                        .into_iter()
                        .chain(last.detected.values())
                        .chain(last.oriented.values())
                        .chain(candidate.expanded.values()),
                );
                differences.palm_diagnostic_difference =
                    differences.palm_diagnostic_difference.max(delta);
            }
        }
        differences
    }
}

impl From<hand::FrameResult> for HandFrame {
    fn from(frame: hand::FrameResult) -> Self {
        Self {
            hands: frame
                .hands
                .into_iter()
                .map(|hand| Hand {
                    viewport_landmarks: hand.viewport_landmarks,
                    object_landmarks: hand.object_landmarks,
                    presence_score: hand.presence_score,
                    handedness_index: i32::from(hand.handedness == hand::Handedness::Right),
                    handedness_score: hand.handedness_score,
                })
                .collect(),
            palm_detections: frame
                .palm_detections
                .into_iter()
                .map(|palm| Palm {
                    score: palm.score,
                    detected: palm.detected.into(),
                    oriented: palm.oriented.into(),
                    expanded: palm.expanded.into(),
                })
                .collect(),
        }
    }
}

/// Counts comparison outcomes and tracks maximum absolute deltas.
#[derive(Default, Serialize)]
pub(super) struct Differences {
    pub(super) count_differences: usize,
    pub(super) detector_differences: usize,
    pub(super) handedness_differences: usize,
    pub(super) landmark_count_differences: usize,
    pub(super) non_finite_pairs: usize,
    pub(super) compared: usize,
    pub(super) identical_landmarks: usize,
    pub(super) coordinate_difference: f64,
    pub(super) metadata_difference: f64,
    pub(super) palm_diagnostic_difference: f64,
}

impl Differences {
    /// Returns whether the results differ under the replay's existing exit criteria.
    pub(super) fn failed(&self) -> bool {
        self.count_differences > 0
            || self.detector_differences > 0
            || self.handedness_differences > 0
            || self.landmark_count_differences > 0
            || self.non_finite_pairs > 0
    }

    /// Includes numerical deltas even when the command only reports them as diagnostics.
    pub(super) fn different(&self) -> bool {
        self.failed()
            || self.coordinate_difference > 0.0
            || self.metadata_difference > 0.0
            || self.palm_diagnostic_difference > 0.0
    }

    /// Includes one frame in the aggregate counts and maxima.
    pub(super) fn accumulate(&mut self, frame: &Self) {
        self.count_differences += frame.count_differences;
        self.detector_differences += frame.detector_differences;
        self.handedness_differences += frame.handedness_differences;
        self.landmark_count_differences += frame.landmark_count_differences;
        self.non_finite_pairs += frame.non_finite_pairs;
        self.compared += frame.compared;
        self.identical_landmarks += frame.identical_landmarks;
        self.coordinate_difference = self.coordinate_difference.max(frame.coordinate_difference);
        self.metadata_difference = self.metadata_difference.max(frame.metadata_difference);
        self.palm_diagnostic_difference = self
            .palm_diagnostic_difference
            .max(frame.palm_diagnostic_difference);
    }

    /// Records coordinate differences independently of detection scores and regions.
    fn record_landmarks(
        &mut self,
        reference: impl IntoIterator<Item = f32>,
        candidate: impl IntoIterator<Item = f32>,
    ) {
        let non_finite_before = self.non_finite_pairs;
        let delta = self.max_delta(reference, candidate);
        self.compared += 1;
        self.identical_landmarks +=
            usize::from(delta == 0.0 && self.non_finite_pairs == non_finite_before);
        self.coordinate_difference = self.coordinate_difference.max(delta);
    }

    /// Records differences in scores and regions.
    fn record_metadata(
        &mut self,
        reference: impl IntoIterator<Item = f32>,
        candidate: impl IntoIterator<Item = f32>,
    ) {
        let delta = self.max_delta(reference, candidate);
        self.metadata_difference = self.metadata_difference.max(delta);
    }

    /// Compares finite pairs and counts non-finite output without ending the replay.
    fn max_delta(
        &mut self,
        reference: impl IntoIterator<Item = f32>,
        candidate: impl IntoIterator<Item = f32>,
    ) -> f64 {
        reference
            .into_iter()
            .zip(candidate)
            .fold(0.0_f64, |largest, (a, b)| {
                if a.is_finite() && b.is_finite() {
                    largest.max((f64::from(a) - f64::from(b)).abs())
                } else {
                    self.non_finite_pairs += 1;
                    largest
                }
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_different_landmark_count_still_allows_comparison_of_the_next_face() {
        let frame = |first: Vec<[f32; 3]>, second| FaceFrame {
            face_detector_ran: true,
            faces: [first, vec![second]]
                .into_iter()
                .map(|landmarks| Face {
                    landmarks,
                    presence_score: 1.0,
                    rect_from_landmarks: Rect::from_values(0.5, 0.5, 0.4, 0.4, 0.0),
                })
                .collect(),
        };
        let reference = frame(vec![[0.0; 3]], [0.5, 0.0, 0.0]);
        let candidate = frame(vec![[0.0; 3]; 2], [0.75, 0.0, 0.0]);
        let differences = reference.compare(&candidate);
        assert!(differences.failed());
        assert_eq!(differences.landmark_count_differences, 1);
        assert_eq!(differences.compared, 1);
        assert_eq!(differences.coordinate_difference, 0.25);
    }
}
