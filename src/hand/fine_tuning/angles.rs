//! Measures the same directed segment pairs for the reference and the Torch loss.

use tch::{Kind, Tensor};

use super::{Example, LANDMARK_COUNT, palm_shape::{ArcTarget, PalmShapeLoss, ThumbCmcTarget}};

/// One angle between two directed segments in MediaPipe landmark order.
#[derive(Clone, Copy)]
pub struct SegmentAngle {
    name: &'static str,
    segments: [[usize; 2]; 2],
}

impl SegmentAngle {
    /// Defines two vectors extending away from their first landmark.
    pub const fn new(name: &'static str, segments: [[usize; 2]; 2]) -> Self {
        Self { name, segments }
    }
}

/// Describes one reference angle and the spread across verified views of the target pose.
pub struct AngleStatistics {
    pub name: &'static str,
    pub segments: [[usize; 2]; 2],
    pub mean_degrees: f64,
    pub p05_degrees: f64,
    pub p95_degrees: f64,
    pub population_variance_degrees_squared: f64,
}

/// Holds mean angles and optional palm-relative targets from verified target-pose views.
pub struct ReferencePose {
    angles: Vec<AngleStatistics>,
    cosines: Tensor,
    /// Each segment has a start and end index tensor in angle order.
    segment_indices: [[Tensor; 2]; 2],
    palm_shape: PalmShapeLoss,
}

impl ReferencePose {
    /// Computes statistics in degrees and prepares the cosine of each mean for the loss.
    pub fn from_landmarks<'a>(
        definitions: &[SegmentAngle],
        landmarks: impl IntoIterator<Item = &'a [[f32; 3]; LANDMARK_COUNT]>,
    ) -> Result<Self, String> {
        if definitions.is_empty() {
            return Err("a reference pose requires at least one angle".to_owned());
        }
        for angle in definitions {
            if angle.segments.iter().any(|&[start, end]| {
                start >= LANDMARK_COUNT || end >= LANDMARK_COUNT || start == end
            }) {
                return Err(format!("invalid landmark segment for {}", angle.name));
            }
        }
        let mut measurements = vec![Vec::new(); definitions.len()];
        for points in landmarks {
            for (angle, values) in definitions.iter().zip(&mut measurements) {
                values.push(measure_angle(angle.name, angle.segments, points)?);
            }
        }
        if measurements[0].is_empty() {
            return Err(
                "a reference pose requires at least one verified target-pose view".to_owned(),
            );
        }
        let angles: Vec<_> = definitions
            .iter()
            .zip(measurements)
            .map(|(angle, mut values)| {
                values.sort_unstable_by(f64::total_cmp);
                let mean = values.iter().sum::<f64>() / values.len() as f64;
                let variance = values
                    .iter()
                    .map(|value| (value - mean).powi(2))
                    .sum::<f64>()
                    / values.len() as f64;
                AngleStatistics {
                    name: angle.name,
                    segments: angle.segments,
                    mean_degrees: mean,
                    p05_degrees: percentile(&values, 0.05),
                    p95_degrees: percentile(&values, 0.95),
                    population_variance_degrees_squared: variance,
                }
            })
            .collect();
        let cosines = angles
            .iter()
            .map(|angle| angle.mean_degrees.to_radians().cos() as f32)
            .collect::<Vec<_>>();
        let segment_indices = std::array::from_fn(|segment| {
            std::array::from_fn(|endpoint| {
                let indices: Vec<_> = definitions
                    .iter()
                    .map(|angle| angle.segments[segment][endpoint] as i64)
                    .collect();
                Tensor::from_slice(&indices)
            })
        });
        Ok(Self {
            angles,
            cosines: Tensor::from_slice(&cosines),
            segment_indices,
            palm_shape: PalmShapeLoss::default(),
        })
    }

    /// Adds signed depth targets for the middle and ring MCPs on every crop, measured in palm breadths.
    pub fn with_transverse_arch_loss(mut self, mean_offsets: [f64; 2], weight: f64) -> Result<Self, String> {
        self.palm_shape.transverse = Some(ArcTarget::new(mean_offsets, weight)?);
        Ok(self)
    }

    /// Adds in-plane targets for the middle and ring MCPs on every crop, positive toward the fingertips.
    pub fn with_coronal_arc_loss(mut self, mean_offsets: [f64; 2], weight: f64) -> Result<Self, String> {
        self.palm_shape.coronal = Some(ArcTarget::new(mean_offsets, weight)?);
        Ok(self)
    }

    /// Sets the reference thumb CMC's across-palm and along-palm distances in palm widths.
    pub fn with_thumb_cmc_in_plane_loss(mut self, coordinates: [f64; 2], weight: f64) -> Result<Self, String> {
        self.palm_shape.thumb_cmc = Some(ThumbCmcTarget::new(coordinates, weight)?);
        Ok(self)
    }

    /// Lists the measurements in the order used for the training targets.
    pub fn statistics(&self) -> &[AngleStatistics] {
        &self.angles
    }

    /// Averages the absolute difference from each reference angle in degrees for one hand.
    pub fn mean_absolute_angle_error_degrees(
        &self,
        landmarks: &[[f32; 3]; LANDMARK_COUNT],
    ) -> Result<f64, String> {
        let mut error = 0.0;
        for reference in &self.angles {
            error += (measure_angle(reference.name, reference.segments, landmarks)?
                - reference.mean_degrees)
                .abs();
        }
        Ok(error / self.angles.len() as f64)
    }

    /// Returns a differentiable rotation-invariant mean squared cosine error for each crop.
    pub(super) fn errors(&self, points: &Tensor) -> Tensor {
        let unit = |[start, end]: &[Tensor; 2]| {
            let vector = points.index_select(1, end) - points.index_select(1, start);
            let length = vector
                .square()
                .sum_dim_intlist(&[2_i64][..], true, Kind::Float)
                .clamp_min(1e-16)
                .sqrt();
            vector / length
        };
        let [a, b] = self.segment_indices.each_ref().map(unit);
        let cosines = (a * b).sum_dim_intlist(&[2_i64][..], false, Kind::Float);
        (cosines - &self.cosines)
            .square()
            .mean_dim(&[1_i64][..], false, Kind::Float)
    }

    /// Adds palm arcs for every crop and the in-plane thumb CMC loss for crops supervised by the reference pose.
    pub(super) fn add_palm_shape_errors(
        &self, errors: Tensor, prediction: &Tensor, batch: &[Example<'_>], reference_mask: Option<&Tensor>,
    ) -> Tensor {
        self.palm_shape.add_errors(
            errors, prediction, batch.iter().map(|example| example.crop.original_prediction.handedness), reference_mask,
        )
    }
}

/// Computes the unsigned angle between two directed 3D segments from a verified landmark set.
fn measure_angle(
    name: &str,
    [first, second]: [[usize; 2]; 2],
    points: &[[f32; 3]; LANDMARK_COUNT],
) -> Result<f64, String> {
    let segment = |[from, to]: [usize; 2]| {
        nalgebra::Vector3::from(points[to].map(f64::from))
            - nalgebra::Vector3::from(points[from].map(f64::from))
    };
    let a = segment(first);
    let b = segment(second);
    let denominator = a.norm() * b.norm();
    if !(denominator.is_finite() && denominator > 0.0) {
        return Err(format!(
            "landmarks have a zero-length or non-finite segment for {name}"
        ));
    }
    Ok((a.dot(&b) / denominator)
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees())
}

/// Interpolates between adjacent ordered measurements at the requested fractional rank.
fn percentile(values: &[f64], fraction: f64) -> f64 {
    let rank = fraction * (values.len() - 1) as f64;
    let before = values[rank.floor() as usize];
    let after = values[rank.ceil() as usize];
    before + (after - before) * rank.fract()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supplied_geometry_is_used_for_reference_evaluation_and_loss() {
        let definitions = [SegmentAngle::new("test angle", [[0, 1], [0, 2]])];
        let mut points = [[0.0_f32; 3]; LANDMARK_COUNT];
        points[1] = [1.0, 0.0, 0.0];
        points[2] = [0.0, 0.0, 1.0];
        let reference = ReferencePose::from_landmarks(&definitions, [&points]).unwrap();
        assert_eq!(reference.statistics()[0].mean_degrees, 90.0);

        points[2] = [1.0, 0.0, 1.0];
        let error = reference
            .mean_absolute_angle_error_degrees(&points)
            .unwrap();
        assert!((error - 45.0).abs() < 1e-10);
        let prediction =
            Tensor::from_slice(points.as_flattened()).view([1, LANDMARK_COUNT as i64, 3]);
        assert!((reference.errors(&prediction).double_value(&[0]) - 0.5).abs() < 1e-6);
    }
}
