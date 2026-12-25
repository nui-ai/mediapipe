//! Differentiable hand-relative angles for training many recordings of individually fixed poses.

use super::{FineTuner, LANDMARK_COUNT, TrainingCrop};
use crate::hand::Handedness;
use tch::{Kind, Tensor};

const ANGLE_COUNT: usize = 22;
// One-off diagnostic. Set to false to train on all 22 angles again.
const INDEX_PIP_ONLY: bool = true;
const INDEX_PIP: i64 = 1; // The first three columns are index MCP, PIP and DIP flexion.

/// Angles in radians ordered by finger (index through pinky, MCP through DIP), adjacent spread,
/// thumb CMC/MCP/IP, adjacent wrist rays and finally wrist–thumb CMC–index MCP.
#[derive(Clone, Copy, Debug)]
pub struct SinglePoseAngles([f32; ANGLE_COUNT]);

impl SinglePoseAngles {
    /// Measures one prediction using the model's camera-relative hand label.
    pub fn measure(landmarks: &[[f32; 3]; LANDMARK_COUNT], side: Handedness) -> Result<Self, String> {
        let points = Tensor::from_slice(landmarks.as_flattened()).view([1, LANDMARK_COUNT as i64, 3]);
        let values = angles(&points, &[side]).view([-1]);
        let mut result = [0.0; ANGLE_COUNT];
        values.copy_data(&mut result, ANGLE_COUNT);
        if !result.iter().all(|angle: &f32| angle.is_finite()) {
            return Err("a reference hand has undefined pose angles".to_owned());
        }
        Ok(Self(result))
    }

    /// Averages the individual measurements in one recording, unwrapping signed flexions around the first view.
    pub fn mean(references: &[Self]) -> Result<Self, String> {
        let first = references.first().ok_or("a single pose recording needs a reference frame")?;
        let mut sums = [0.0_f64; ANGLE_COUNT];
        for reference in references {
            for (index, sum) in sums.iter_mut().enumerate() {
                let mut angle = f64::from(reference.0[index]);
                if index < 12 {
                    let start = f64::from(first.0[index]);
                    let delta = angle - start;
                    angle = start + delta.sin().atan2(delta.cos());
                }
                *sum += angle;
            }
        }
        Ok(Self(sums.map(|sum| (sum / references.len() as f64) as f32)))
    }

    /// Returns the 22 reference measurements in radians.
    pub fn radians(&self) -> &[f32; ANGLE_COUNT] { &self.0 }

    /// Reports the mean angular distance over all 22 measurements for a saved prediction.
    pub fn mean_error_degrees(&self, prediction: &Self) -> f64 {
        self.0.iter().zip(prediction.0).map(|(&target, actual)| {
            let delta = f64::from(actual) - f64::from(target);
            delta.sin().atan2(delta.cos()).abs().to_degrees()
        }).sum::<f64>() / ANGLE_COUNT as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a planar palm with curved fingers and a non-collinear thumb.
    fn hand() -> [[f32; 3]; LANDMARK_COUNT] {
        let mut points = [[0.0; 3]; LANDMARK_COUNT];
        points[1..5].copy_from_slice(&[[-1.4, 0.4, 0.2], [-2.0, 1.2, 0.4], [-2.2, 1.6, 0.1], [-2.2, 1.8, -0.3]]);
        for finger in 0..4 {
            let x = finger as f32 - 1.5;
            let mcp = 5 + finger * 4;
            points[mcp..mcp+4].copy_from_slice(&[
                [x, 4.0, 0.0], [1.1*x, 5.0, -0.2], [1.2*x, 5.7, -0.7], [1.25*x, 5.9, -1.2],
            ]);
        }
        points
    }

    /// A near-normal segment remains supervised by the full 22-angle objective.
    #[test]
    fn supports_steep_spread_and_mixed_recording_gradients() {
        let a = hand();
        let mut b = a;
        b[6] = [-1.49, 4.01, -1.0];
        let targets = [a, b].map(|pose| SinglePoseAngles::measure(&pose, Handedness::Left).unwrap());
        let mean = SinglePoseAngles::mean(&targets).unwrap();
        assert!(SinglePoseAngles::mean(&[]).is_err());
        for ((&left, &right), &angle) in targets[0].0.iter().zip(&targets[1].0).zip(mean.radians()) {
            assert!((angle - (left + right) * 0.5).abs() < 1e-5);
        }
        let points = Tensor::from_slice([a, b].as_flattened().as_flattened()).view([2, 21, 3]).set_requires_grad(true);
        let measured = angles(&points, &[Handedness::Left; 2]);
        let target = Tensor::from_slice(&targets.map(|pose| pose.0).as_flattened()).view([2, 22]);
        assert!(angle_loss(&measured, &target).double_value(&[]) < 1e-10);
        let swapped = angle_loss(&measured, &target.flip([0]));
        assert!(swapped.double_value(&[]) > 0.001);
        swapped.backward();
        let gradient = points.grad();
        assert_eq!(gradient.isfinite().all().int64_value(&[]), 1);
        assert!(gradient.abs().sum(Kind::Float).double_value(&[]) > 0.0);
    }

    /// Only index PIP contributes to the diagnostic, with equal weight per crop.
    #[test]
    fn index_pip_loss_ignores_other_angles_and_averages_over_crops() {
        let mut values = [[1.0_f32; ANGLE_COUNT]; 2];
        values[0][1] = 0.25;
        values[1][1] = -0.5;
        let predictions = Tensor::from_slice(values.as_flattened()).view([2, 22]).set_requires_grad(true);
        let targets = Tensor::zeros_like(&predictions);
        let loss = index_pip_loss(&predictions, &targets);
        assert!((loss.double_value(&[]) - 0.15625).abs() < 1e-6);
        loss.backward();
        let mut expected = [[0.0_f32; ANGLE_COUNT]; 2];
        expected[0][1] = 0.25;
        expected[1][1] = -0.5;
        assert!(predictions.grad().allclose(&Tensor::from_slice(expected.as_flattened()).view([2, 22]), 1e-5, 1e-6, false));
    }

    /// Signed palmward flexion survives a mirror and an exchange of hand labels.
    #[test]
    fn flexion_is_signed_and_pose_is_view_independent() {
        let points = hand();
        let mirrored = points.map(|[x,y,z]| [-x + 2.0, -z, y]);
        let original = SinglePoseAngles::measure(&points, Handedness::Left).unwrap();
        let reflected = SinglePoseAngles::measure(&mirrored, Handedness::Right).unwrap();
        assert!(original.mean_error_degrees(&reflected) < 0.0001);
        let backward = SinglePoseAngles::measure(&points, Handedness::Right).unwrap();
        assert!(original.0[0] > 0.0);
        assert!((backward.0[0] + original.0[0]).abs() < 1e-6);
    }
}

impl FineTuner {
    /// Trains on the selected angles of each recording's reference while evaluation measures all 22.
    pub fn step_single_pose(&mut self, batch: &[(&TrainingCrop, &SinglePoseAngles)]) -> Result<f64, String> {
        if batch.is_empty() { return Err("a single pose batch requires at least one crop".to_owned()); }
        let features: Vec<_> = batch.iter().map(|(crop, _)| &crop.features).collect();
        let sides: Vec<_> = batch.iter().map(|(crop, _)| crop.original_prediction().handedness).collect();
        let targets: Vec<_> = batch.iter().flat_map(|(_, reference)| reference.0).collect();
        let points = self.forward(&Tensor::cat(&features, 0));
        let targets = Tensor::from_slice(&targets).view([-1, ANGLE_COUNT as i64]);
        let predictions = angles(&points, &sides);
        let loss = if INDEX_PIP_ONLY {
            index_pip_loss(&predictions, &targets)
        } else {
            angle_loss(&predictions, &targets)
        };
        self.optimize(&loss)
    }
}

/// Selects the index finger's middle joint before averaging, so its loss is not divided by 22.
fn index_pip_loss(predictions: &Tensor, targets: &Tensor) -> Tensor {
    angle_loss(&predictions.select(1, INDEX_PIP), &targets.select(1, INDEX_PIP))
}

/// Uses the shortest signed turn, including when flexion crosses the ±π boundary.
fn angle_loss(predictions: &Tensor, targets: &Tensor) -> Tensor {
    let delta = predictions - targets;
    delta.sin().atan2(&delta.cos()).square().mean(Kind::Float)
}

/// Reduces the last axis of a batch of three-dimensional vectors.
fn dot(a: &Tensor, b: &Tensor) -> Tensor {
    (a * b).sum_dim_intlist(&[-1_i64][..], false, Kind::Float)
}

/// Normalizes the last axis, keeping the leading crop and finger dimensions.
fn unit(vector: &Tensor) -> Tensor {
    vector / vector.norm_scalaropt_dim(2.0, [-1], true)
}

/// Measures the unsigned 3D angle between directed segments in radians.
fn unsigned_angle(a: &Tensor, b: &Tensor) -> Tensor {
    a.cross(b, -1).norm_scalaropt_dim(2.0, [-1], false).atan2(&dot(a, b))
}

/// Measures the 22 angles on a batch of MediaPipe hands in landmark order.
fn angles(points: &Tensor, sides: &[Handedness]) -> Tensor {
    let wrist = points.narrow(1, 0, 1);
    let fingers = points.narrow(1, 5, 16).view([-1, 4, 4, 3]);
    let [mcp, pip, dip, tip] = [0, 1, 2, 3].map(|i| fingers.select(2, i));
    let rays = &mcp - &wrist;
    let proximal = &pip - &mcp;
    let flexion = finger_flexion(&rays, &proximal, &(&dip - &pip), &(tip - dip), sides);
    let spread = adjacent_spread(&rays, &proximal);
    let thumb = points.narrow(1, 1, 4) - points.narrow(1, 0, 4);
    let thumb_bends = unsigned_angle(&thumb.narrow(1, 0, 3), &thumb.narrow(1, 1, 3));
    let knuckles = unsigned_angle(&rays.narrow(1, 0, 3), &rays.narrow(1, 1, 3));
    let cmc = points.narrow(1, 1, 1);
    let thumb_base = unsigned_angle(&(wrist - &cmc), &(mcp.narrow(1, 0, 1) - cmc));
    Tensor::cat(&[flexion, spread, thumb_bends, knuckles, thumb_base], 1)
}

/// Measures flexion after projecting each outgoing bone onto the local bend plane.
/// The minimal rotation carrying one bone onto the next transports the bend direction without roll.
fn finger_flexion(rays: &Tensor, proximal: &Tensor, middle: &Tensor, distal: &Tensor, sides: &[Handedness]) -> Tensor {
    // Core reverses camera labels to infer the physical hand. The normal points into the palm.
    let signs: Vec<f32> = sides.iter().map(|side| match side {
        Handedness::Left => -1.0,
        Handedness::Right => 1.0,
    }).collect();
    let across = rays.select(1, 3) - rays.select(1, 0);
    let palmar = across.cross(&rays.select(1, 1), -1) * Tensor::from_slice(&signs).unsqueeze(1);
    let mut forward = unit(rays);
    let mut flexion = unit(&forward.cross(&palmar.unsqueeze(1).expand_as(&forward), -1)).cross(&forward, -1);
    let mut bends = Vec::with_capacity(3);
    for (index, bone) in [proximal, middle, distal].into_iter().enumerate() {
        let outgoing = unit(bone);
        let along = dot(&forward, &outgoing);
        let bend = dot(&flexion, &outgoing);
        bends.push(bend.atan2(&along));
        if index == 2 { break; }
        // Parallel transport on the unit sphere is equivalent to rotating about forward × outgoing.
        flexion = &flexion - (&forward + &outgoing) * (bend / (along + 1.0)).unsqueeze(-1);
        forward = outgoing;
    }
    Tensor::stack(&bends, 2).flatten(1, 2)
}

/// Measures each adjacent pair in its own wrist–knuckles plane, including near-normal projections.
fn adjacent_spread(rays: &Tensor, proximal: &Tensor) -> Tensor {
    let a = rays.narrow(1, 0, 3);
    let b = rays.narrow(1, 1, 3);
    let forward = unit(&(&a + &b));
    let normal = unit(&forward.cross(&(&b - &a), -1));
    let across = normal.cross(&forward, -1);
    let projected = |start| {
        let segment = proximal.narrow(1, start, 3);
        (dot(&segment, &forward), dot(&segment, &across))
    };
    let (ax, ay) = projected(0);
    let (bx, by) = projected(1);
    let turn = (&ax * &by - &ay * &bx).atan2(&(&ax * &bx + &ay * &by));
    turn.clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2)
}
