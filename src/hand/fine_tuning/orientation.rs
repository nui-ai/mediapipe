//! Preserves camera-relative palm orientation on individual reviewed crops, independently of the similarity fit.

use super::LANDMARK_COUNT;
use nalgebra::Vector3;
use tch::{Kind, Tensor};

/// The angular error already uses the marked hand's squared radius to match the alignment term's units.
pub const ORIENTATION_WEIGHT: f64 = 1.0;

/// Three orthonormal directions in the metric head's crop coordinates.
#[derive(Clone, Copy, Debug)]
pub struct OrientationTarget([[f64; 3]; 3]);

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
        Ok(Self([x.into(), z.cross(&x).into(), z.into()]))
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

/// For two unit vectors the lengths of their difference and sum are twice the sine and cosine of half the angle.
/// atan2 avoids the singular derivative of acos at agreement. Only marked rows enter the palm calculation.
/// Dividing by all crops gives a mark the same coefficient regardless of its neighbors in the shuffled batch.
pub(super) fn loss<'a>(
    predictions: &Tensor, marked: impl Iterator<Item = (usize, &'a OrientationTarget, f64)>,
) -> Result<Tensor, String> {
    let mut rows = Vec::new();
    let mut targets = Vec::new();
    let mut squared_radii = Vec::new();
    for (row, target, squared_radius) in marked {
        rows.push(row as i64);
        targets.push(target.0);
        squared_radii.push(squared_radius);
    }
    if rows.is_empty() { return Ok(Tensor::zeros([], (Kind::Double, predictions.device()))); }
    let points = predictions.index_select(0, &Tensor::from_slice(&rows)).to_kind(Kind::Double);
    let predicted = axes(&points)?;
    let expected = Tensor::from_slice(targets.as_flattened().as_flattened()).view([-1, 3, 3]);
    let difference = (&predicted - &expected).norm_scalaropt_dim(2.0, [-1], false);
    let sum = (&predicted + &expected).norm_scalaropt_dim(2.0, [-1], false);
    let angles = difference.atan2(&sum) * 2.0;
    let mean_square = angles.square().mean_dim(&[1_i64][..], false, Kind::Double);
    Ok((mean_square * Tensor::from_slice(&squared_radii)).sum(Kind::Double) / predictions.size()[0] as f64)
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
        let value = loss(&points, [(0, &target, 1.0)].into_iter()).unwrap();
        assert!(value.double_value(&[]) < 1e-12);
        value.backward();
        assert!(points.grad().abs().max().double_value(&[]) < 1e-6);
    }

    /// Every quarter turn leaves one axis fixed and moves the other two by pi/2. Unmarked crops contribute no gradient.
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
            let error = loss(&points, [(1, &target, 4.0), (2, &matching, 1.0)].into_iter()).unwrap();
            let expected = 4.0 * 2.0 * std::f64::consts::FRAC_PI_2.powi(2) / 3.0 / 3.0;
            assert!((error.double_value(&[]) - expected).abs() < 1e-10);
            error.backward();
            let gradient = points.grad();
            assert_eq!(gradient.isfinite().all().int64_value(&[]), 1);
            assert_eq!(gradient.get(0).abs().max().double_value(&[]), 0.0);
            assert_eq!(gradient.get(2).abs().max().double_value(&[]), 0.0);
            assert!(gradient.get(1).abs().max().double_value(&[]) > 0.1);
            assert_eq!(gradient.get(1).get(8).abs().max().double_value(&[]), 0.0);
            let updated = points.detach() - gradient * 0.01;
            assert!(loss(&updated, [(1, &target, 4.0)].into_iter()).unwrap().double_value(&[]) < expected);
        }
    }

    /// Marks require a plane. An unmarked batch makes no orientation demand, even on collapsed inputs.
    #[test]
    fn only_marked_palms_need_axes() {
        let mut invalid = palm();
        invalid[17] = invalid[5];
        assert!(OrientationTarget::from_recording(&invalid, 0.0).is_err());
        let points = Tensor::from_slice(invalid.as_flattened()).view([1, 21, 3]);
        assert_eq!(loss(&points, std::iter::empty()).unwrap().double_value(&[]), 0.0);
        let target = OrientationTarget::from_recording(&palm(), 0.0).unwrap();
        assert!(loss(&points, [(0, &target, 1.0)].into_iter()).is_err());
    }
}
