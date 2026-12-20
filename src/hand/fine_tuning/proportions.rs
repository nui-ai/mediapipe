//! Scale-independent supervision from calibrated segment lengths.

use tch::{Kind, Tensor};

use super::LANDMARK_COUNT;

/// Penalizes differences between the predicted and calibrated ratios of segment lengths.
pub struct ProportionsLoss {
    starts: Tensor,
    ends: Tensor,
    calibrated_logs: Tensor,
    pairwise_factor: f64,
    pub(super) weight: f64,
}

impl ProportionsLoss {
    /// Builds a loss from landmark-index pairs and positive segment lengths in a common unit.
    pub fn new(segments: &[([usize; 2], f64)], weight: f64) -> Result<Self, String> {
        if !weight.is_finite() || weight <= 0.0 {
            return Err("hand proportions weight must be positive and finite".to_owned());
        }
        if segments.len() < 2 {
            return Err(
                "at least two calibrated segments are required to compare proportions".to_owned(),
            );
        }
        let mut starts = Vec::with_capacity(segments.len());
        let mut ends = Vec::with_capacity(segments.len());
        let mut logs = Vec::with_capacity(segments.len());
        for &([start, end], length) in segments {
            if start >= LANDMARK_COUNT || end >= LANDMARK_COUNT || start == end {
                return Err(format!(
                    "invalid calibrated segment endpoints {start} and {end}"
                ));
            }
            if !length.is_finite() || length <= 0.0 {
                return Err(format!(
                    "calibrated segment {start}–{end} needs a positive, finite length"
                ));
            }
            starts.push(start as i64);
            ends.push(end as i64);
            logs.push(length.ln() as f32);
        }
        let count = segments.len() as f64;
        Ok(Self {
            starts: Tensor::from_slice(&starts),
            ends: Tensor::from_slice(&ends),
            calibrated_logs: Tensor::from_slice(&logs),
            pairwise_factor: 2.0 * count / (count - 1.0),
            weight,
        })
    }

    /// Returns one mean squared log-ratio error per crop.
    pub(super) fn errors(&self, points: &Tensor) -> Tensor {
        let segments = points.index_select(1, &self.ends) - points.index_select(1, &self.starts);
        let squared_lengths = segments
            .square()
            .sum_dim_intlist(&[2_i64][..], false, Kind::Float);
        let log_stretch = squared_lengths.clamp_min(1e-16)
            .log() * 0.5 - &self.calibrated_logs;
        let centered = &log_stretch - log_stretch.mean_dim(&[1_i64][..], true, Kind::Float);
        // The mean square over all unordered differences is twice the sample variance.
        centered.square().mean_dim(&[1_i64][..], false, Kind::Float)
            * self.pairwise_factor
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_all_ratios_independently_of_scale_rotation_and_translation() {
        let loss =
            ProportionsLoss::new(&[([0, 1], 1.0), ([0, 2], 2.0), ([0, 3], 4.0)], 0.5).unwrap();
        let points = Tensor::from_slice(&[
            7.0_f32, 8.0, 9.0, 7.0, 11.0, 9.0, 1.0, 8.0, 9.0, 7.0, 8.0, 21.0, 7.0, 8.0, 9.0, 7.0,
            14.0, 9.0, 1.0, 8.0, 9.0, 7.0, 8.0, 21.0,
        ])
        .view([2, 4, 3])
        .set_requires_grad(true);
        let errors = loss.errors(&points);
        assert!(errors.double_value(&[0]).abs() < 1e-12);
        let expected = (2.0 / 3.0) * 2.0_f64.ln().powi(2);
        assert!((errors.double_value(&[1]) - expected).abs() < 1e-6);
        errors.sum(Kind::Float).backward();
        assert!(points.grad().isfinite().all().int64_value(&[]) != 0);
        assert!(points.grad().abs().max().double_value(&[]) > 0.0);
    }
}
