//! Preserves camera-relative palm orientation on individual reviewed crops, independently of the similarity fit.

use super::{BatchLoss, LANDMARK_COUNT};
use nalgebra::Vector3;
use tch::{Kind, Tensor};

/// Multiplier for squared palm rotation relative to squared hand shape angle.
pub const ORIENTATION_WEIGHT: f64 = 1.0;

/// The desired palm axes in crop coordinates and this example's share of orientation supervision.
#[derive(Clone, Copy, Debug)]
pub struct OrientationTarget {
    axes: [[f64; 3]; 3],
    // An explicit share can yield a multiplier of exactly one and still belongs on the selected curve.
    loss_multiplier: Option<f64>,
}

impl OrientationTarget {
    /// Removes the same viewport roll that inference adds to its metric output.
    /// Both frames use identical landmark identities, so handedness would reverse the same two axes on both sides.
    pub fn from_recording(landmarks: &[[f32; 3]; LANDMARK_COUNT], rotation_radians: f32) -> Result<Self, String> {
        let (sin, cos) = (-f64::from(rotation_radians)).sin_cos();
        let point = |i: usize| {
            let [x, y, z] = landmarks[i].map(f64::from);
            Vector3::new(cos * x - sin * y, sin * x + cos * y, z)
        };
        let along = point(9) - point(0);
        let across = point(17) - point(5);
        let normal = across.cross(&along);
        if !along.iter().chain(normal.iter()).all(|v| v.is_finite()) {
            return Err("non-finite marked palm coordinates or crop rotation".into());
        }
        let x = along.try_normalize(0.0).ok_or("the marked wrist and middle MCP coincide")?;
        let z = normal.try_normalize(0.0).ok_or("the marked index and pinky MCPs do not define a plane with the wrist-to-middle MCP direction")?;
        Ok(Self { axes: [x.into(), z.cross(&x).into(), z.into()], loss_multiplier: None })
    }

    /// Scales this crop's orientation penalty and gradient before averaging over the full batch.
    /// Landmark alignment and the session-wide orientation coefficient are independent of this setting.
    pub fn with_loss_multiplier(mut self, factor: f64) -> Result<Self, String> {
        if !factor.is_finite() || factor <= 0.0 {
            return Err("orientation loss multiplier must be positive and finite".into());
        }
        self.loss_multiplier = Some(factor);
        Ok(self)
    }
}

/// Forms the same right-handed triad as the marked target, with gradients through both cross products.
fn axes(points: &Tensor) -> Result<Tensor, String> {
    let along = points.select(1, 9) - points.select(1, 0);
    let across = points.select(1, 17) - points.select(1, 5);
    let normal = across.cross(&along, -1);
    let unit = |v: Tensor| {
        let length = v.norm_scalaropt_dim(2.0, [-1], true);
        v / length
    };
    let x = unit(along);
    let z = unit(normal);
    let y = z.cross(&x, -1);
    let frame = Tensor::stack(&[x, y, z], 1);
    if frame.isfinite().all().int64_value(&[]) == 0 {
        return Err("undefined predicted orientation on a marked crop (invalid or collinear palm landmarks)".into());
    }
    Ok(frame)
}

/// Shortest whole-palm angle in [0, pi] for each marked prediction, in radians.
/// The axes are rows. For their relative rotation, the skew part has Frobenius norm
/// 2 sqrt(2) sin(theta), and the trace is 1 + 2 cos(theta). atan2 avoids acos at agreement.
/// At exactly pi the two shortest paths tie and the norm gives a zero gradient.
fn geodesic_angle(predicted: &Tensor, expected: &Tensor) -> Tensor {
    let relative = predicted.bmm(&expected.transpose(1, 2));
    let skew = &relative - relative.transpose(1, 2);
    let sine = skew.norm_scalaropt_dim(2.0, [1, 2], false) / (2.0 * std::f64::consts::SQRT_2);
    let trace = relative.diagonal(0, 1, 2).sum_dim_intlist(&[1_i64][..], false, Kind::Double);
    sine.atan2(&((trace - 1.0) * 0.5))
}

/// Each eligible crop contributes its squared palm angle in radians times its own multiplier.
pub(super) fn loss<'a>(
    predictions: &Tensor, marked: impl Iterator<Item = (usize, &'a OrientationTarget)>,
) -> Result<BatchLoss, String> {
    scaled_loss(predictions, marked.map(|(row, target)| (row, target, 1.0)))
}

/// A scale of one gives squared radians. The original metric loss used the recording's mean squared radius.
/// The denominator counts every crop, so boosting one target leaves the coefficients of its neighbors intact.
fn scaled_loss<'a>(
    predictions: &Tensor, marked: impl Iterator<Item = (usize, &'a OrientationTarget, f64)>,
) -> Result<BatchLoss, String> {
    let mut rows = Vec::new();
    let mut targets = Vec::new();
    let mut coefficients = Vec::new();
    let mut selected = Vec::new();
    for (row, target, scale) in marked {
        rows.push(row as i64);
        targets.push(target.axes);
        coefficients.push(scale * target.loss_multiplier.unwrap_or(1.0));
        selected.push(target.loss_multiplier.is_some());
    }
    let crops = predictions.size()[0];
    if rows.is_empty() {
        return Ok(BatchLoss::from_errors(Tensor::zeros([0], (Kind::Double, predictions.device())), crops, &[], 1.0));
    }
    let points = predictions.index_select(0, &Tensor::from_slice(&rows)).to_kind(Kind::Double);
    let predicted = axes(&points)?;
    let expected = Tensor::from_slice(targets.as_flattened().as_flattened()).view([-1, 3, 3]);
    let squared_angles = geodesic_angle(&predicted, &expected).square();
    Ok(BatchLoss::from_errors(squared_angles * Tensor::from_slice(&coefficients), crops, &selected, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat palm with its long axis along Y and its wrist at the origin.
    fn palm() -> [[f32; 3]; LANDMARK_COUNT] {
        let mut points = [[0.0; 3]; LANDMARK_COUNT];
        points[5] = [-1.0, 1.0, 0.0];
        points[9] = [0.0, 2.0, 0.0];
        points[17] = [1.0, 1.0, 0.0];
        points
    }

    /// The marked view has its own camera roll. Translation, hand scale and fingertip edits cannot change its three axes.
    #[test]
    fn removes_crop_rotation_and_ignores_size_and_fingers() {
        let mut marked = palm().map(|[x, y, z]| [3.0 - 2.0 * y, 1.0 + 2.0 * x, z]);
        marked[8] = [1.0, 9.0, -10.0];
        let target = OrientationTarget::from_recording(&marked, std::f32::consts::FRAC_PI_2).unwrap();
        let points = Tensor::from_slice(palm().as_flattened()).view([1, 21, 3]).set_requires_grad(true);
        let value = loss(&points, [(0, &target)].into_iter()).unwrap().total;
        assert!(value.double_value(&[]) < 1e-12);
        value.backward();
        assert!(points.grad().abs().max().double_value(&[]) < 1e-6);
    }

    /// Equal errors in one minibatch isolate the per-target coefficient in both the mean and its derivatives.
    #[test]
    fn multiplier_scales_one_loss_and_its_gradient() {
        let original = palm();
        let target = OrientationTarget::from_recording(&original, 0.0).unwrap();
        let boosted = target.with_loss_multiplier(100.0).unwrap();
        let turned = original.map(|[x, y, z]| [-y, x, z]);
        let batch = [turned, turned, turned];
        let points = Tensor::from_slice(batch.as_flattened().as_flattened()).view([-1, 21, 3]).set_requires_grad(true);
        let readings = loss(&points, [(0, &target), (1, &boosted)].into_iter()).unwrap();
        let unit = std::f64::consts::FRAC_PI_2.powi(2) / 3.0;
        assert!((readings.ordinary - unit).abs() < 1e-10);
        assert!((readings.selected.unwrap() - 100.0 * unit).abs() < 1e-10);
        let error = readings.total;
        let expected = 101.0 * std::f64::consts::FRAC_PI_2.powi(2) / 3.0;
        assert!((error.double_value(&[]) - expected).abs() < 1e-10);
        error.backward();
        let gradient = points.grad();
        assert!(gradient.get(0).abs().max().double_value(&[]) > 0.1);
        assert!((gradient.get(1) - gradient.get(0) * 100.0).abs().max().double_value(&[]) < 1e-4);
        assert_eq!(gradient.get(2).abs().max().double_value(&[]), 0.0);
    }

    /// A quarter turn costs the full squared angle about any axis. Unmarked crops contribute no gradient.
    #[test]
    fn equal_axis_costs_and_independent_frame_targets() {
        let original = palm();
        let target = OrientationTarget::from_recording(&original, 0.0).unwrap();
        let turns = [
            original.map(|[x, y, z]| [x, -z, y]),
            original.map(|[x, y, z]| [z, y, -x]),
            original.map(|[x, y, z]| [-y, x, z]),
        ];
        for turned in turns {
            let matching = OrientationTarget::from_recording(&turned, 0.0).unwrap();
            let batch = [original, turned, turned];
            let points = Tensor::from_slice(batch.as_flattened().as_flattened()).view([-1, 21, 3]).set_requires_grad(true);
            let error = loss(&points, [(1, &target), (2, &matching)].into_iter()).unwrap().total;
            let expected = std::f64::consts::FRAC_PI_2.powi(2) / 3.0;
            assert!((error.double_value(&[]) - expected).abs() < 1e-10);
            error.backward();
            let gradient = points.grad();
            assert_eq!(gradient.isfinite().all().int64_value(&[]), 1);
            assert_eq!(gradient.get(0).abs().max().double_value(&[]), 0.0);
            assert_eq!(gradient.get(2).abs().max().double_value(&[]), 0.0);
            assert!(gradient.get(1).abs().max().double_value(&[]) > 0.1);
            assert_eq!(gradient.get(1).get(8).abs().max().double_value(&[]), 0.0);
            let updated = points.detach() - gradient * 0.01;
            assert!(loss(&updated, [(1, &target)].into_iter()).unwrap().total.double_value(&[]) < expected);
        }
    }

    /// The former metric penalty ties the cost of the same rotation to the recording's hand size.
    #[test]
    fn metric_orientation_scales_with_squared_radius() {
        let original = palm();
        let target = OrientationTarget::from_recording(&original, 0.0).unwrap();
        let turned = original.map(|[x, y, z]| [-y, x, z]);
        let points = Tensor::from_slice(turned.as_flattened()).view([1, 21, 3]);
        let angular = loss(&points, [(0, &target)].into_iter()).unwrap().ordinary;
        for size in [1.0, 2.0] {
            let hand = original.map(|point| point.map(|x| x * size));
            let squared_radius = super::super::AlignmentTarget::new(&hand).unwrap().mean_squared_radius();
            let metric = scaled_loss(&points, [(0, &target, squared_radius)].into_iter()).unwrap().ordinary;
            assert!((metric - squared_radius * angular).abs() < 1e-12);
        }
    }

    /// Cycling the three coordinates is a 120-degree turn about a body diagonal.
    /// Each individual axis moves only 90 degrees, which would understate this error.
    #[test]
    fn measures_the_whole_turn_about_a_diagonal() {
        let original = palm();
        let target = OrientationTarget::from_recording(&original, 0.0).unwrap();
        let rotated = original.map(|[x, y, z]| [z, x, y]);
        let points = Tensor::from_slice(rotated.as_flattened()).view([1, 21, 3]);
        let value = loss(&points, [(0, &target)].into_iter()).unwrap().total;
        let radians = 2.0 * std::f64::consts::PI / 3.0;
        assert!((value.double_value(&[]) - radians.powi(2)).abs() < 1e-12);
    }

    /// Differentiating the actual landmark loss along a roll gives twice the signed shortest angle.
    /// Exactly at a half turn the value is defined, but neither correction direction is preferred.
    #[test]
    fn roll_gradient_uses_the_shorter_path_on_both_sides_of_a_half_turn() {
        use std::f64::consts::PI;
        let target = OrientationTarget::from_recording(&palm(), 0.0).unwrap();
        let original = Tensor::from_slice(palm().as_flattened()).view([1, 21, 3]).to_kind(Kind::Double);
        for angle in [0.0, 1e-8, -1e-8, 0.5, PI - 1e-7, PI + 1e-7] {
            let roll = Tensor::from(angle).set_requires_grad(true);
            let (sin, cos) = (roll.sin(), roll.cos());
            let x = original.select(2, 0);
            let y = original.select(2, 1);
            let rotated = Tensor::stack(&[&x * &cos - &y * &sin, &x * &sin + &y * &cos, original.select(2, 2)], 2);
            let value = loss(&rotated, [(0, &target)].into_iter()).unwrap().total;
            let shortest = if angle > PI { angle - 2.0 * PI } else { angle };
            assert!((value.double_value(&[]) - shortest.powi(2)).abs() < 1e-12);
            value.backward();
            assert!((roll.grad().double_value(&[]) - 2.0 * shortest).abs() < 1e-10);
        }

        let opposite = palm().map(|[x, y, z]| [-x, -y, z]);
        let points = Tensor::from_slice(opposite.as_flattened()).view([1, 21, 3]).set_requires_grad(true);
        let value = loss(&points, [(0, &target)].into_iter()).unwrap().total;
        assert!((value.double_value(&[]) - PI.powi(2)).abs() < 1e-12);
        value.backward();
        assert_eq!(points.grad().isfinite().all().int64_value(&[]), 1);
    }

    /// Marks require a plane. An unmarked batch makes no orientation demand, even on collapsed inputs.
    #[test]
    fn only_marked_palms_need_axes() {
        let mut invalid = palm();
        invalid[17] = invalid[5];
        assert!(OrientationTarget::from_recording(&invalid, 0.0).is_err());
        let points = Tensor::from_slice(invalid.as_flattened()).view([1, 21, 3]);
        assert_eq!(loss(&points, std::iter::empty()).unwrap().total.double_value(&[]), 0.0);
        let target = OrientationTarget::from_recording(&palm(), 0.0).unwrap();
        assert!(loss(&points, [(0, &target)].into_iter()).is_err());
    }
}
