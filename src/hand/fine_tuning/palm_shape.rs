//! Trains middle and ring MCP offsets and thumb positions in the palm frame.

use super::super::Handedness;
use tch::{Kind, Tensor};

/// The two reference offsets for one measurement direction and its weight in the loss.
pub(super) struct ArcTarget {
    mean_offsets: Tensor,
    weight: f64,
}

impl ArcTarget {
    /// Accepts signed offsets expressed as fractions of palm breadth.
    pub(super) fn new(mean_offsets: [f64; 2], weight: f64) -> Result<Self, String> {
        let mean_offsets = mean_offsets.map(|offset| offset as f32);
        if !mean_offsets.iter().all(|offset| offset.is_finite()) || !weight.is_finite() || weight <= 0.0 {
            return Err("palm arc loss requires finite offsets and a positive, finite weight".to_owned());
        }
        Ok(Self { mean_offsets: Tensor::from_slice(&mean_offsets), weight })
    }

    /// Averages the squared signed-offset errors for the two knuckles in each crop.
    fn errors(&self, offsets: &[Tensor; 2], axis: &Tensor) -> Tensor {
        let projections = offsets.each_ref().map(|offset| {
            (offset * axis).sum_dim_intlist(&[1_i64][..], true, Kind::Float)
        });
        (Tensor::cat(&projections, 1) - &self.mean_offsets).square().mean_dim(&[1_i64][..], false, Kind::Float) * self.weight
    }
}

/// Holds optional palm arc targets for all crops and a thumb target for the reference pose.
#[derive(Default)]
pub(super) struct PalmShapeLoss {
    pub(super) transverse: Option<ArcTarget>,
    pub(super) coronal: Option<ArcTarget>,
    pub(super) thumb: Option<ThumbPositionTarget>,
}

/// Expected signed thumb coordinates in palm widths, in CMC, MCP, IP and tip order.
pub(super) struct ThumbPositionTarget {
    coordinates: Tensor,
    weight: f64,
}

impl ThumbPositionTarget {
    /// Validates the reference positions and weight before the first batch.
    pub(super) fn new(coordinates: [[f64; 3]; 4], weight: f64) -> Result<Self, String> {
        let coordinates = coordinates.map(|position| position.map(|value| value as f32));
        if !coordinates.as_flattened().iter().all(|value| value.is_finite()) || !weight.is_finite() || weight <= 0.0 {
            return Err("thumb position loss requires finite palm coordinates and a positive, finite weight".to_owned());
        }
        Ok(Self { coordinates: Tensor::from_slice(coordinates.as_flattened()).view([4, 3]), weight })
    }

    /// Averages the squared 3D distances across the four thumb landmarks in each crop.
    fn errors(&self, coordinates: &Tensor) -> Tensor {
        (coordinates - &self.coordinates).square().sum_dim_intlist(&[2_i64][..], false, Kind::Float)
            .mean_dim(&[1_i64][..], false, Kind::Float) * self.weight
    }
}

impl PalmShapeLoss {
    /// Adds the arc errors throughout the batch and the thumb errors on the selected crops.
    pub(super) fn add_errors(
        &self, mut errors: Tensor, points: &Tensor, handedness: impl IntoIterator<Item = Handedness>, reference_mask: Option<&Tensor>,
    ) -> Tensor {
        let thumb_target = self.thumb.as_ref().zip(reference_mask);
        if self.transverse.is_none() && self.coronal.is_none() && thumb_target.is_none() { return errors; }
        let [wrist, index, middle, ring, pinky] = [0, 5, 9, 13, 17].map(|point| points.select(1, point));
        let across = pinky - &index;
        let breadth = vector_length(&across);
        let across = across / &breadth;
        let normal = across.cross(&(&index - wrist), 1);
        let normal = &normal / vector_length(&normal);
        let toward_fingertips = normal.cross(&across, 1);
        let offsets = [middle, ring].map(|point| (point - &index) / &breadth);
        if self.transverse.is_some() || thumb_target.is_some() {
            // Core flips the model's camera-relative labels to get physical handedness.
            let dorsal_signs: Vec<f32> = handedness.into_iter().map(|side| match side {
                Handedness::Left => 1.0,
                Handedness::Right => -1.0,
            }).collect();
            let dorsal = &normal * Tensor::from_slice(&dorsal_signs).unsqueeze(1);
            if let Some(target) = &self.transverse {
                errors = errors + target.errors(&offsets, &dorsal);
            }
            if let Some((target, mask)) = thumb_target {
                let basis = Tensor::stack(&[&across, &toward_fingertips, &dorsal], 2);
                let thumb = (points.narrow(1, 1, 4) - index.unsqueeze(1)) / breadth.unsqueeze(1);
                let thumb_errors = target.errors(&thumb.matmul(&basis));
                errors = errors + thumb_errors.where_self(mask, &Tensor::zeros_like(&thumb_errors));
            }
        }
        if let Some(target) = &self.coronal {
            errors = errors + target.errors(&offsets, &toward_fingertips);
        }
        errors
    }
}

/// Keeps the forward and backward normalization finite as predicted landmarks approach coincidence.
fn vector_length(vectors: &Tensor) -> Tensor {
    vectors.square().sum_dim_intlist(&[1_i64][..], true, Kind::Float).clamp_min(1e-16).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks both axes and knuckles against the viewer's sign convention for mirrored hands.
    #[test]
    fn both_knuckles_receive_gradients_with_the_viewer_sign_convention() {
        let mut right = [[0.0_f32; 3]; 21];
        right[5] = [-2.0, 5.0, 0.0];
        right[9] = [-1.0, 5.8, 0.8];
        right[13] = [1.0, 4.6, -0.4];
        right[17] = [2.0, 5.0, 0.0];
        let left = right.map(|[x, y, z]| [-x, y, z]);
        let points = Tensor::from_slice([right, left].as_flattened().as_flattened())
            .view([2, 21, 3]).set_requires_grad(true);
        let loss = PalmShapeLoss {
            transverse: Some(ArcTarget::new([0.10, 0.05], 1.0).unwrap()),
            coronal: Some(ArcTarget::new([0.05, 0.10], 2.0).unwrap()),
            thumb: None,
        };
        let base_errors = Tensor::zeros([2], (Kind::Float, tch::Device::Cpu));
        let errors = loss.add_errors(base_errors, &points, [Handedness::Left, Handedness::Right], None);
        // Both pairs of offsets are 0.20 and -0.10 palm breadths for either hand.
        let transverse = (0.10_f64.powi(2) + 0.15_f64.powi(2)) / 2.0;
        let coronal = (0.15_f64.powi(2) + 0.20_f64.powi(2)) / 2.0;
        let expected = transverse + 2.0 * coronal;
        for crop in 0..2 {
            assert!((errors.double_value(&[crop]) - expected).abs() < 1e-7);
        }
        errors.sum(Kind::Float).backward();
        let gradient = points.grad();
        assert!(gradient.double_value(&[0, 9, 1]) > 0.0);
        assert!(gradient.double_value(&[0, 13, 1]) < 0.0);
        assert!(gradient.double_value(&[0, 9, 2]) > 0.0);
        assert!(gradient.double_value(&[0, 13, 2]) < 0.0);
    }

    /// Matches the viewer's palm-frame fixture and charges a known shift along the pinky direction.
    #[test]
    fn thumb_position_loss_matches_palm_frame_and_penalizes_a_pinkyward_shift() {
        let mut right = [[0.0_f32; 3]; 21];
        right[5] = [-2.0, 5.0, 0.0];
        right[17] = [2.0, 5.0, 0.0];
        right[1..5].copy_from_slice(&[
            [-0.8, 1.0, -0.8], [-2.0, 2.2, -1.6], [-2.8, 3.8, -2.4], [-3.2, 5.6, -2.8],
        ]);
        let left = right.map(|[x, y, z]| [-2.0 * x + 1.0, 2.0 * y - 2.0, 2.0 * z + 3.0]);
        let mut shifted = right;
        shifted[4][0] += 2.0;
        let points = Tensor::from_slice([right, left, shifted, shifted].as_flattened().as_flattened())
            .view([4, 21, 3]).set_requires_grad(true);
        let target = [[0.30, -1.0, -0.20], [0.0, -0.7, -0.40], [-0.20, -0.30, -0.60], [-0.30, 0.15, -0.70]];
        let loss = PalmShapeLoss { thumb: Some(ThumbPositionTarget::new(target, 1.0).unwrap()), ..Default::default() };
        let base = Tensor::zeros([4], (Kind::Float, tch::Device::Cpu));
        let mask = Tensor::from_slice(&[true, true, true, false]);
        let errors = loss.add_errors(base, &points, [Handedness::Left, Handedness::Right, Handedness::Left, Handedness::Left], Some(&mask));
        assert!(errors.double_value(&[0]) < 1e-10);
        assert!(errors.double_value(&[1]) < 1e-10);
        assert!((errors.double_value(&[2]) - 0.0625).abs() < 1e-6);
        assert_eq!(errors.double_value(&[3]), 0.0);
        errors.sum(Kind::Float).backward();
        assert!(points.grad().double_value(&[2, 4, 0]) > 0.0);
        assert_eq!(points.grad().double_value(&[3, 4, 0]), 0.0);
    }
}
