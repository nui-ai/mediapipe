//! Fits a predicted hand to a marked hand by a proper rotation, translation and one positive scale.

use super::LANDMARK_COUNT;
use crate::hand::palm_shape::proper_rotation;
use nalgebra::{Matrix3, SMatrix};
use tch::{Kind, Tensor};

/// Each column is one metric landmark, in the model's original landmark order.
type Points = SMatrix<f64, 3, LANDMARK_COUNT>;

/// Centers coordinates so the translation minimizing squared distances is implicit.
fn center(mut points: Points) -> Result<Points, String> {
    if !points.iter().all(|x| x.is_finite()) { return Err("non-finite 3D hand landmarks".into()); }
    let centroid = points.column_sum() / LANDMARK_COUNT as f64;
    for mut point in points.column_iter_mut() { point -= centroid; }
    if points.norm_squared() <= 1e-16 { return Err("the hand landmarks have collapsed to a point".into()); }
    Ok(points)
}

/// Centered 3D landmarks that set the hand shape and metric scale for similarity fitting.
#[derive(Clone, Copy, Debug)]
pub struct Reference(Points);

impl Reference {
    /// The original orientation penalty used the recording's squared radius to convert radians squared to metric units.
    #[cfg(test)]
    pub(super) fn mean_squared_radius(&self) -> f64 {
        self.0.norm_squared() / LANDMARK_COUNT as f64
    }

    /// Builds a fixed target from all 21 metric landmarks in model order. The fit removes translation
    /// and rotation, so a saved prediction can supply its landmarks directly in camera coordinates.
    pub fn new(points: &[[f32; 3]; LANDMARK_COUNT]) -> Result<Self, String> {
        let points = Points::from_fn(|axis, i| f64::from(points[i][axis]));
        Ok(Self(center(points)?))
    }

    /// Fits each marked prediction to the first before averaging, so changing viewpoint cannot flatten the target.
    pub(super) fn mean(views: &[Self]) -> Result<Self, String> {
        let (first, rest) = views.split_first().ok_or("missing marked hand")?;
        if rest.is_empty() { return Ok(*first); }
        let mut sum = first.0;
        for view in rest {
            let (rotation, scale) = first.fit(&view.0)?;
            sum += rotation * view.0 * scale;
        }
        Ok(Self(center(sum / views.len() as f64)?))
    }

    /// Umeyama fit from the centered prediction into reference coordinates.
    /// Using predicted squared spread in the denominator makes uniform shrinking ineffective.
    fn fit(&self, prediction: &Points) -> Result<(Matrix3<f64>, f64), String> {
        let spread = prediction.norm_squared();
        if !spread.is_finite() || spread <= 1e-16 { return Err("non-finite or collapsed hand prediction".into()); }
        let rotation = proper_rotation(self.0 * prediction.transpose()).ok_or("cannot align hand landmarks")?;
        let scale = (rotation * prediction).dot(&self.0) / spread;
        if !scale.is_finite() || scale <= 0.0 { return Err("undefined scale for hand alignment".into()); }
        Ok((rotation, scale))
    }
}

/// Pairs each scaled prediction with its reference in the prediction's axes, avoiding a batched rotation.
/// The fitted rotation and scale minimize squared distance, so their derivatives contribute zero
/// to the gradient of that distance. The centered prediction stays on the gradient path.
fn aligned_landmarks(points: &Tensor, references: &[Reference]) -> Result<(Tensor, Tensor), String> {
    if points.size() != [references.len() as i64, LANDMARK_COUNT as i64, 3] || references.is_empty() {
        return Err("hand alignment requires one reference for each 21-point prediction".into());
    }
    let points = points.to_kind(Kind::Double);
    let centered = &points - points.mean_dim(&[1_i64][..], true, Kind::Double);
    let mut targets = vec![[0.0_f64; 3 * LANDMARK_COUNT]; references.len()];
    let count = targets.len() * 3 * LANDMARK_COUNT;
    centered.detach().copy_data(targets.as_flattened_mut(), count);
    let mut scales = Vec::with_capacity(references.len());
    for (i, (xyz, reference)) in targets.iter_mut().zip(references).enumerate() {
        let prediction = Points::from_column_slice(xyz);
        let (rotation, scale) = reference.fit(&prediction).map_err(|error| format!("crop {i}: {error}"))?;
        let target = rotation.transpose() * reference.0;
        xyz.copy_from_slice(target.as_slice());
        scales.push(scale);
    }
    let targets = Tensor::from_slice(targets.as_flattened()).view_as(&centered);
    let fitted = centered * Tensor::from_slice(&scales).view([-1, 1, 1]);
    Ok((fitted, targets))
}

/// Returns one mean squared 3D distance per crop, in squared reference units.
pub(super) fn errors(points: &Tensor, references: &[Reference]) -> Result<Tensor, String> {
    let (fitted, targets) = aligned_landmarks(points, references)?;
    let residual = fitted - targets;
    Ok(residual.square().sum_dim_intlist(&[1_i64, 2][..], false, Kind::Double) / LANDMARK_COUNT as f64)
}

/// Returns one shape loss per crop in squared radians. Each centered hand forms a 63D vector.
/// After rotation, the optimal scale projects the reference onto the prediction.
/// The perpendicular residual and the projection have lengths proportional to sin and cos
/// of the shape angle. Using atan2 on those lengths keeps the gradient finite at agreement
/// and avoids rounding the normalized residual to one before asin near a right angle.
///
/// For a fixed reference, the squared angle increases monotonically with mean squared distance.
/// Backpropagation therefore scales each landmark's own 3D residual gradient by the same
/// positive factor per crop, keeping the direction and relative strength of each correction.
pub(super) fn squared_shape_angles(points: &Tensor, references: &[Reference]) -> Result<Tensor, String> {
    let (fitted, targets) = aligned_landmarks(points, references)?;
    let residual_length = (&fitted - &targets).norm_scalaropt_dim(2.0, [1, 2], false);
    // The fitted length has the right value but its scale is detached, so differentiate the projection explicitly.
    let dot = (&fitted * &targets).sum_dim_intlist(&[1_i64, 2][..], false, Kind::Double);
    let projection = dot / fitted.norm_scalaropt_dim(2.0, [1, 2], false);
    Ok(residual_length.atan2(&projection).square())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An asymmetric 3D configuration makes a mirror distinguishable from any rotation.
    fn target() -> [[f32; 3]; LANDMARK_COUNT] {
        std::array::from_fn(|i| [(i % 4) as f32, (i / 4) as f32, ((i * i + 3) % 7) as f32 * 0.25])
    }

    /// Translation, proper rotation and positive scale are free, but reflection and moving one fingertip cost error.
    #[test]
    fn fits_each_crop_independently_without_mirroring() {
        let hand = target();
        let reference = Reference::new(&hand).unwrap();
        let moved = hand.map(|[x, y, z]| [4.0 * y + 3.0, -4.0 * x + 1.0, 4.0 * z - 6.0]);
        let mirrored = hand.map(|[x, y, z]| [-x, y, z]);
        let mut wrong = hand;
        wrong[8][0] += 1.0;
        let large = wrong.map(|p| p.map(|v| 8.0 * v));
        let mean = Reference::mean(&[reference, Reference::new(&moved).unwrap()]).unwrap();
        let batch = [moved, mirrored, wrong, large, wrong];
        let targets = [mean, reference, reference, reference, Reference::new(&wrong).unwrap()];
        let points = Tensor::from_slice(batch.as_flattened().as_flattened()).view([-1, 21, 3]);
        let errors = errors(&points, &targets).unwrap();
        let values = Vec::<f64>::try_from(errors).unwrap();
        assert!(values[0] < 1e-20 && values[4] < 1e-20);
        assert!(values[1] > 0.1 && values[2] > 0.01);
        assert!((values[2] - values[3]).abs() < 1e-12);
    }

    /// Swapping the long and short axes gives a cosine of 4/5. Changing target size cannot change the angle.
    #[test]
    fn shape_angle_ignores_reference_size_and_has_a_finite_gradient_at_agreement() {
        let mut hand = [[0.0_f32; 3]; LANDMARK_COUNT];
        hand[5][0] = -2.0;
        hand[17][0] = 2.0;
        hand[0][1] = -1.0;
        hand[9][1] = 1.0;
        let reference = Reference::new(&hand).unwrap();
        let large = Reference::new(&hand.map(|point| point.map(|x| x * 8.0))).unwrap();
        let changed = hand.map(|[x, y, z]| [x * 0.5, y * 2.0, z]);
        let batch = [hand, changed, changed];
        let points = Tensor::from_slice(batch.as_flattened().as_flattened()).view([-1, 21, 3]).set_requires_grad(true);
        let angles = squared_shape_angles(&points, &[reference, reference, large]).unwrap();
        let expected = 0.8_f64.acos().powi(2);
        assert_eq!(angles.double_value(&[0]), 0.0);
        for row in [1, 2] {
            assert!((angles.double_value(&[row]) - expected).abs() < 1e-12);
        }
        angles.sum(Kind::Double).backward();
        let gradient = points.grad();
        assert_eq!(gradient.get(0).abs().max().double_value(&[]), 0.0);
        assert!((gradient.get(1) - gradient.get(2)).abs().max().double_value(&[]) < 1e-7);
    }

    /// Nearly perpendicular shapes can have a residual that rounds to the full reference length.
    #[test]
    fn nearly_orthogonal_shapes_still_give_a_finite_correction() {
        let mut hand = [[0.0_f32; 3]; LANDMARK_COUNT];
        hand[5][0] = -1.0;
        hand[17][0] = 1.0;
        hand[0][1] = -1e-10;
        hand[9][1] = 1e-10;
        let reference = Reference::new(&hand).unwrap();
        let swapped = hand.map(|[x, y, z]| [x * 1e-10, y * 1e10, z]);
        let points = Tensor::from_slice(swapped.as_flattened()).view([1, 21, 3]).set_requires_grad(true);
        let angle = squared_shape_angles(&points, &[reference]).unwrap();
        let expected = std::f64::consts::FRAC_PI_2 - 2.0 * 1e-10_f64.atan();
        assert!((angle.double_value(&[0]) - expected.powi(2)).abs() < 1e-12);
        angle.backward();
        assert_eq!(points.grad().isfinite().all().int64_value(&[]), 1);
        assert!(points.grad().abs().max().double_value(&[]) > 0.1);
    }

    /// Refitting at both perturbations checks the gradient through every landmark coordinate.
    #[test]
    fn gradient_matches_refitted_central_differences_even_for_a_flat_hand() {
        for measure in [errors, squared_shape_angles] {
            check_gradient(measure);
        }
    }

    /// Compare autograd with a fresh similarity fit for each perturbation of a single crop.
    fn check_gradient(measure: fn(&Tensor, &[Reference]) -> Result<Tensor, String>) {
        for flat in [false, true] {
            let mut hand = target();
            if flat { for point in &mut hand { point[2] = 0.0; } }
            let reference = Reference::new(&hand).unwrap();
            let mut xyz = hand.map(|[x, y, z]| [2.0 * f64::from(z) + 1.0, 2.0 * f64::from(x), 2.0 * f64::from(y) - 1.0]);
            xyz[8][1] += 0.7;
            xyz[13][2] -= 0.4;
            let evaluate = |values: &[[f64; 3]; LANDMARK_COUNT]| {
                let points = Tensor::from_slice(values.as_flattened()).view([1, 21, 3]).set_requires_grad(true);
                let loss = measure(&points, &[reference]).unwrap().mean(Kind::Double);
                (points, loss)
            };
            let (points, loss) = evaluate(&xyz);
            loss.backward();
            let gradient = points.grad();
            let delta = 1e-5;
            for i in 0..LANDMARK_COUNT {
                for axis in 0..3 {
                    let mut plus = xyz;
                    let mut minus = xyz;
                    plus[i][axis] += delta;
                    minus[i][axis] -= delta;
                    let numeric = (evaluate(&plus).1.double_value(&[]) - evaluate(&minus).1.double_value(&[])) / (2.0 * delta);
                    let analytic = gradient.double_value(&[0, i as i64, axis as i64]);
                    assert!((analytic - numeric).abs() < 1e-8, "flat={flat}, point {i}, axis {axis}: {analytic} vs {numeric}");
                }
            }
        }
    }

    /// A collapsed crop or a non-finite point must be rejected before fitting the rotation.
    #[test]
    fn rejects_undefined_fits() {
        let mut invalid = target();
        invalid[17][0] = f32::NAN;
        let zero = [[0.0_f32; 3]; LANDMARK_COUNT];
        let reference = Reference::new(&target()).unwrap();
        for points in [zero, invalid] {
            assert!(Reference::new(&points).is_err());
            let prediction = Tensor::from_slice(points.as_flattened()).view([1, 21, 3]);
            assert!(errors(&prediction, &[reference]).is_err());
        }
    }
}
