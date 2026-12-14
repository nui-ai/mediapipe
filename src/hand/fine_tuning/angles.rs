//! Measures the same directed segment pairs for the reference and the Torch loss.

use tch::{Kind, Tensor};

use super::LANDMARK_COUNT;

/// One angle between two directed segments in MediaPipe landmark order.
#[derive(Clone, Copy)]
struct SegmentAngle {
    name: &'static str,
    first: [i64; 2],
    second: [i64; 2],
}

impl SegmentAngle {
    /// Defines two vectors extending away from their first landmark.
    const fn new(name: &'static str, first: [i64; 2], second: [i64; 2]) -> Self {
        Self {
            name,
            first,
            second,
        }
    }
}

// Consecutive finger segments, wrist rays for finger spread, and finger bases against the knuckle line.
const ANGLES: [SegmentAngle; 23] = [
    SegmentAngle::new("thumb CMC bend", [0, 1], [1, 2]),
    SegmentAngle::new("thumb MCP bend", [1, 2], [2, 3]),
    SegmentAngle::new("thumb IP bend", [2, 3], [3, 4]),
    SegmentAngle::new("index MCP bend", [0, 5], [5, 6]),
    SegmentAngle::new("index PIP bend", [5, 6], [6, 7]),
    SegmentAngle::new("index DIP bend", [6, 7], [7, 8]),
    SegmentAngle::new("middle MCP bend", [0, 9], [9, 10]),
    SegmentAngle::new("middle PIP bend", [9, 10], [10, 11]),
    SegmentAngle::new("middle DIP bend", [10, 11], [11, 12]),
    SegmentAngle::new("ring MCP bend", [0, 13], [13, 14]),
    SegmentAngle::new("ring PIP bend", [13, 14], [14, 15]),
    SegmentAngle::new("ring DIP bend", [14, 15], [15, 16]),
    SegmentAngle::new("pinky MCP bend", [0, 17], [17, 18]),
    SegmentAngle::new("pinky PIP bend", [17, 18], [18, 19]),
    SegmentAngle::new("pinky DIP bend", [18, 19], [19, 20]),
    SegmentAngle::new("thumb-index spread", [0, 1], [0, 5]),
    SegmentAngle::new("index-middle spread", [0, 5], [0, 9]),
    SegmentAngle::new("middle-ring spread", [0, 9], [0, 13]),
    SegmentAngle::new("ring-pinky spread", [0, 13], [0, 17]),
    SegmentAngle::new("index against knuckle line", [5, 9], [5, 6]),
    SegmentAngle::new("middle against knuckle line", [5, 9], [9, 10]),
    SegmentAngle::new("ring against knuckle line", [9, 13], [13, 14]),
    SegmentAngle::new("pinky against knuckle line", [13, 17], [17, 18]),
];

/// Describes one reference angle and the spread across verified views of the target pose.
pub struct AngleStatistics {
    pub name: &'static str,
    pub segments: [[usize; 2]; 2],
    pub mean_degrees: f64,
    pub p05_degrees: f64,
    pub p95_degrees: f64,
    pub population_variance_degrees_squared: f64,
}

/// Holds mean angles from verified target-pose views and their descriptive statistics.
pub struct ReferencePose {
    angles: Vec<AngleStatistics>,
    cosines: Tensor,
}

impl ReferencePose {
    /// Computes statistics in degrees and prepares the cosine of each mean for the loss.
    pub fn from_landmarks<'a>(
        landmarks: impl IntoIterator<Item = &'a [[f32; 3]; LANDMARK_COUNT]>,
    ) -> Result<Self, String> {
        let mut measurements: [Vec<f64>; ANGLES.len()] = std::array::from_fn(|_| Vec::new());
        for points in landmarks {
            for (angle, values) in ANGLES.iter().zip(&mut measurements) {
                values.push(measure_angle(*angle, points)?);
            }
        }
        if measurements[0].is_empty() {
            return Err(
                "a reference pose requires at least one verified target-pose view".to_owned(),
            );
        }
        let angles: Vec<_> = ANGLES
            .into_iter()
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
                    segments: [
                        angle.first.map(|index| index as usize),
                        angle.second.map(|index| index as usize),
                    ],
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
        Ok(Self {
            angles,
            cosines: Tensor::from_slice(&cosines),
        })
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
        for (&angle, reference) in ANGLES.iter().zip(&self.angles) {
            error += (measure_angle(angle, landmarks)? - reference.mean_degrees).abs();
        }
        Ok(error / ANGLES.len() as f64)
    }

    /// Returns a differentiable rotation-invariant mean squared cosine error for each crop.
    pub(super) fn errors(&self, points: &Tensor) -> Tensor {
        let indices = |select: &dyn Fn(&SegmentAngle) -> i64| {
            Tensor::from_slice(&ANGLES.iter().map(select).collect::<Vec<_>>())
        };
        let unit = |start, end| {
            let vector = points.index_select(1, &end) - points.index_select(1, &start);
            let length = vector
                .square()
                .sum_dim_intlist(&[2_i64][..], true, Kind::Float)
                .clamp_min(1e-16)
                .sqrt();
            vector / length
        };
        let a = unit(
            indices(&|angle| angle.first[0]),
            indices(&|angle| angle.first[1]),
        );
        let b = unit(
            indices(&|angle| angle.second[0]),
            indices(&|angle| angle.second[1]),
        );
        let cosines = (a * b).sum_dim_intlist(&[2_i64][..], false, Kind::Float);
        (cosines - &self.cosines)
            .square()
            .mean_dim(&[1_i64][..], false, Kind::Float)
    }
}

/// Computes the unsigned angle between two directed 3D segments from a verified landmark set.
fn measure_angle(angle: SegmentAngle, points: &[[f32; 3]; LANDMARK_COUNT]) -> Result<f64, String> {
    let segment = |[from, to]: [i64; 2]| {
        nalgebra::Vector3::from(points[to as usize].map(f64::from))
            - nalgebra::Vector3::from(points[from as usize].map(f64::from))
    };
    let a = segment(angle.first);
    let b = segment(angle.second);
    let denominator = a.norm() * b.norm();
    if !(denominator.is_finite() && denominator > 0.0) {
        return Err(format!(
            "landmarks have a zero-length or non-finite segment for {}",
            angle.name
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
