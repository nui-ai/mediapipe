//! Palm proportions from four wrist-to-knuckle vectors, independent of translation, scale and orientation.

use nalgebra::{Matrix3, SMatrix, Vector3};

/// The four non-thumb MCPs, in index-to-pinky order, relative to the wrist.
pub(super) const KNUCKLES: [usize; 4] = [5, 9, 13, 17];

/// A unit-length configuration of four 3D vectors. One common scale preserves relative bone lengths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PalmShape(SMatrix<f64, 3, 4>);

impl PalmShape {
    /// Measures wrist and non-thumb MCP positions in metric 3D space.
    pub fn measure(landmarks: &[[f32; 3]; 21]) -> Option<Self> {
        let wrist = Vector3::from(landmarks[0].map(f64::from));
        let rays = KNUCKLES.map(|i| Vector3::from(landmarks[i].map(f64::from)) - wrist);
        Self::normalize(SMatrix::from_columns(&rays))
    }

    /// Removes overall size while leaving the spacing and relative lengths intact.
    fn normalize(rays: SMatrix<f64, 3, 4>) -> Option<Self> {
        let length = rays.norm();
        (length.is_finite() && length > 0.0).then(|| Self(rays / length))
    }

    /// Aligns each marked view to the first before averaging corresponding knuckles.
    pub fn mean(views: &[Self]) -> Option<Self> {
        let (first, rest) = views.split_first()?;
        if rest.is_empty() { return Some(*first); }
        let mut sum = first.0;
        for view in rest {
            sum += view.rotation_to(first)? * view.0;
        }
        Self::normalize(sum)
    }

    /// Measures the angle between the two aligned 12-dimensional unit vectors in degrees.
    /// The chord formula avoids losing precision when the two palms nearly coincide.
    pub fn deviation_degrees(&self, reference: &Self) -> Option<f64> {
        let aligned = self.rotation_to(reference)? * self.0;
        let half_chord = (aligned - reference.0).norm() * 0.5;
        Some((2.0 * half_chord.min(1.0).asin()).to_degrees())
    }

    /// Kabsch fit with the wrist fixed. Correct the least singular direction to exclude reflections.
    pub(super) fn rotation_to(&self, target: &Self) -> Option<Matrix3<f64>> {
        let covariance = target.0 * self.0.transpose();
        proper_rotation(covariance)
    }

    /// Finds the rotated reference closest to the normalized prediction, treated as four columns.
    #[cfg(feature = "fine-tuning")]
    pub(super) fn aligned_target(&self, prediction: &[f64]) -> Option<[f64; 12]> {
        if !prediction.iter().all(|value| value.is_finite()) { return None; }
        let normalized = Self(SMatrix::from_column_slice(prediction));
        let aligned = self.rotation_to(&normalized)? * self.0;
        Some(std::array::from_fn(|i| aligned[i]))
    }
}

/// Finds the least-squares proper rotation for target times source transpose.
/// A negative determinant requires flipping the least singular direction to exclude reflections.
pub(super) fn proper_rotation(covariance: Matrix3<f64>) -> Option<Matrix3<f64>> {
    let svd = covariance.try_svd(true, true, f64::EPSILON, 128)?;
    let mut u = svd.u?;
    let v_t = svd.v_t?;
    if u.determinant() * v_t.determinant() < 0.0 {
        u.column_mut(2).scale_mut(-1.0);
    }
    Some(u * v_t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Places the wrist at the origin and supplies just the four MCPs.
    fn palm() -> [[f32; 3]; 21] {
        let mut hand = [[0.0; 3]; 21];
        for (i, x) in KNUCKLES.into_iter().zip([-1.5, -0.5, 0.5, 1.5]) {
            hand[i] = [x, 4.0, 0.0];
        }
        hand
    }

    /// Rotating and scaling marked views must leave their mean shape intact. Sliding knuckles must cost error.
    #[test]
    fn honors_rigid_motion_and_detects_bunching() {
        let mut points = palm();
        let reference = PalmShape::measure(&points).unwrap();
        let moved = points.map(|[x, y, z]| [3.0 * z + 2.0, 3.0 * x - 1.0, 3.0 * y + 5.0]);
        let rotated = PalmShape::measure(&moved).unwrap();
        let mean = PalmShape::mean(&[reference, rotated]).unwrap();
        assert!(rotated.deviation_degrees(&mean).unwrap() < 1e-6);
        points[9][0] = 0.0;
        points[13][0] = 0.0;
        let bunched = PalmShape::measure(&points).unwrap();
        // Two offsets of half a unit disappear. The squared norm and aligned dot product both become 68.5.
        assert!((bunched.deviation_degrees(&mean).unwrap() - (68.5_f64 / 69.0).sqrt().acos().to_degrees()).abs() < 1e-6);
        assert!(PalmShape::measure(&[[0.0; 3]; 21]).is_none());
    }

    /// A proper rotation cannot hide a reversed transverse arch.
    #[test]
    fn rejects_a_mirror_as_a_perfect_fit() {
        let mut points = palm();
        points[9][2] = 0.5;
        let mirrored = points.map(|[x, y, z]| [x, y, -z]);
        let target = PalmShape::measure(&points).unwrap();
        assert!(PalmShape::measure(&mirrored).unwrap().deviation_degrees(&target).unwrap() > 1.0);
    }
}
