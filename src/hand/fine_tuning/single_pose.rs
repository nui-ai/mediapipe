//! Fits hand shape on every crop and preserves the saved palm axes on individually reviewed views.

use super::{alignment, orientation, BatchLoss, OrientationTarget, ORIENTATION_WEIGHT};

use super::{FineTuner, LANDMARK_COUNT, TrainingCrop};
use crate::hand::{Handedness, PalmShape, palm_shape::KNUCKLES};
use tch::{Kind, Tensor};

const ANGLE_COUNT: usize = 22;

/// A recording's fixed joint-angle and palm-shape targets, measured on the same marked hands.
#[derive(Clone, Copy, Debug)]
pub struct SinglePoseReference {
    pub angles: SinglePoseAngles,
    pub palm: PalmShape,
    /// Centered 3D landmarks in the recording's reference scale.
    landmarks: alignment::Reference,
}

impl SinglePoseReference {
    /// Measures one marked frame before aggregating the references for its recording.
    pub fn measure(points: &[[f32; 3]; LANDMARK_COUNT], side: Handedness) -> Result<Self, String> {
        let angles = SinglePoseAngles::measure(points, side)?;
        let palm = PalmShape::measure(points).ok_or("a marked frame has undefined palm shape")?;
        Ok(Self { angles, palm, landmarks: alignment::Reference::new(points)? })
    }

    /// Averages flexions around the first view and fits all palms to that same view before averaging.
    pub fn mean(marked: &[Self]) -> Result<Self, String> {
        let angles = SinglePoseAngles::mean(&marked.iter().map(|view| view.angles).collect::<Vec<_>>())?;
        let palm = PalmShape::mean(&marked.iter().map(|view| view.palm).collect::<Vec<_>>())
            .ok_or("cannot align the marked palms")?;
        let landmarks = alignment::Reference::mean(&marked.iter().map(|view| view.landmarks).collect::<Vec<_>>())?;
        Ok(Self { angles, palm, landmarks })
    }
}

/// Angles in radians ordered by finger (index through pinky, MCP through DIP), adjacent spread,
/// thumb CMC/MCP/IP, adjacent wrist rays and finally wrist–thumb CMC–index MCP.
#[derive(Clone, Copy, Debug)]
pub struct SinglePoseAngles([f32; ANGLE_COUNT]);

impl SinglePoseAngles {
    /// Measures one prediction using the model's camera-relative hand label.
    pub fn measure(landmarks: &[[f32; 3]; LANDMARK_COUNT], side: Handedness) -> Result<Self, String> {
        let points = Tensor::from_slice(landmarks.as_flattened()).view([1, LANDMARK_COUNT as i64, 3]);
        let (values, _) = pose_angles(&points, &[side]);
        let values = values.view([-1]);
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

    /// The tensor objective and the viewer must measure the same rotation-independent deformation.
    #[test]
    fn palm_loss_matches_the_displayed_angle_and_has_finite_gradients() {
        let original = hand();
        let reference = PalmShape::measure(&original).unwrap();
        let mut bunched = original;
        bunched[9][0] += 0.6;
        bunched[13][2] += 0.4;
        let expected = PalmShape::measure(&bunched).unwrap().deviation_degrees(&reference).unwrap().to_radians().powi(2);
        let rotated = original.map(|[x, y, z]| [2.0 * z, 2.0 * x, 2.0 * y]);
        let points = Tensor::from_slice([bunched, rotated].as_flattened().as_flattened()).view([2, 21, 3]).set_requires_grad(true);
        let loss = palm_loss(&points, &[reference; 2]).unwrap();
        assert!((loss.double_value(&[]) - expected / 2.0).abs() < 1e-6);
        loss.backward();
        let gradient = points.grad();
        assert_eq!(gradient.isfinite().all().int64_value(&[]), 1);
        assert!(gradient.get(0).get(9).abs().max().double_value(&[]) > 1e-5);
        assert_eq!(gradient.get(0).get(10).abs().max().double_value(&[]), 0.0);
        assert!(gradient.get(1).abs().max().double_value(&[]) < 1e-6);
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
        let (measured, _) = pose_angles(&points, &[Handedness::Left; 2]);
        let target = Tensor::from_slice(&targets.map(|pose| pose.0).as_flattened()).view([2, 22]);
        assert!(angle_loss(&measured, &target).double_value(&[]) < 1e-10);
        let swapped = angle_loss(&measured, &target.flip([0]));
        assert!(swapped.double_value(&[]) > 0.001);
        swapped.backward();
        let gradient = points.grad();
        assert_eq!(gradient.isfinite().all().int64_value(&[]), 1);
        assert!(gradient.abs().sum(Kind::Float).double_value(&[]) > 0.0);
    }

    /// The three wrist angles alone receive sixfold gradients. Opposite signed bends still have identical cosines.
    #[test]
    fn cosine_loss_supervises_every_angle_in_each_crop() {
        let predictions = Tensor::full([2, 22], std::f64::consts::FRAC_PI_2, (Kind::Float, tch::Device::Cpu)).set_requires_grad(true);
        let targets = Tensor::zeros_like(&predictions);
        let _ = targets.get(1).fill_(-std::f64::consts::FRAC_PI_2);
        let loss = angle_loss(&predictions, &targets);
        assert!((loss.double_value(&[]) - (19.0 + 3.0 * 6.0) / 44.0).abs() < 1e-6);
        loss.backward();
        let gradient = predictions.grad();
        for index in 0..22 {
            let weight = if (18..21).contains(&index) { 6.0 } else { 1.0 };
            assert!((gradient.double_value(&[0, index]) - weight / 22.0).abs() < 1e-6, "angle {index}");
        }
        assert_eq!(gradient.get(1).abs().max().double_value(&[]), 0.0);
    }

    /// A straight finger may fan at its MCP. Only the PIP and DIP departures from the
    /// transported plane incur error, even with opposing signs in different crops.
    #[test]
    fn hinge_loss_leaves_knuckle_fanning_and_thumb_free() {
        let mut straight = hand();
        for base in [5, 9, 13, 17] {
            for offset in 1..=3 {
                straight[base + offset] = [straight[base][0], 4.0 + offset as f32, 0.0];
            }
        }
        let mut pip = straight;
        pip[7] = [straight[6][0] + 0.5, 5.0 + 0.75_f32.sqrt(), 0.0];
        pip[8] = [pip[7][0] + 0.5, pip[7][1] + 0.75_f32.sqrt(), 0.0];
        let mut dip = straight;
        dip[20] = [straight[19][0] - 0.5, 6.0 + 0.75_f32.sqrt(), 0.0];
        let points = Tensor::from_slice([straight, pip, dip].as_flattened().as_flattened()).view([3, 21, 3]).set_requires_grad(true);
        let (_, sideways) = pose_angles(&points, &[Handedness::Right; 3]);
        assert_eq!(sideways.size(), [3, 8]);
        let angle = std::f64::consts::FRAC_PI_6;
        let expected = Tensor::zeros_like(&sideways);
        let _ = expected.get(1).get(0).fill_(angle);
        let _ = expected.get(2).get(7).fill_(-angle);
        assert!((&sideways - expected).abs().max().double_value(&[]) < 1e-6);
        let loss = hinge_loss(&sideways);
        assert!((loss.double_value(&[]) - 2.0 * angle.powi(2) / 24.0).abs() < 1e-6);
        loss.backward();
        let gradient = points.grad();
        assert_eq!(gradient.isfinite().all().int64_value(&[]), 1);
        assert!(gradient.get(0).abs().max().double_value(&[]) < 1e-6);
        assert_eq!(gradient.narrow(1, 1, 4).abs().max().double_value(&[]), 0.0);
        assert!(gradient.get(1).get(7).get(0).double_value(&[]) > 0.0);
        assert!(gradient.get(2).get(20).get(0).double_value(&[]) < 0.0);
    }

    /// Only violations below the two lower bounds should move. The valid second hand still
    /// counts in the mean, as do the in-range hinges in the first hand.
    #[test]
    fn flexion_overage_only_pushes_hinges_up_to_their_lower_bounds() {
        let limits = Tensor::from_slice(&[-0.2_f32, -0.1]).repeat([4, 1]);
        let term = FlexionOverage { lower_bounds: limits, mode: FlexionOverageMode::Only };
        let mut values = [[0.0_f32; ANGLE_COUNT]; 2];
        values[0][0] = -1.0;
        values[0][1] = -0.45;
        values[0][2] = 2.0;
        values[0][4] = -0.2;
        values[0][5] = -0.1;
        values[0][10] = -0.15;
        values[0][11] = -0.35;
        let pose = Tensor::from_slice(values.as_flattened()).view([2, -1]).set_requires_grad(true);
        let loss = term.loss(&pose);
        assert!((loss.double_value(&[]) - 2.0 * 0.25_f64.powi(2) / 16.0).abs() < 1e-8);
        loss.backward();
        let expected = Tensor::zeros_like(&pose);
        for index in [1, 11] {
            let _ = expected.get(0).get(index).fill_(-0.5 / 16.0);
        }
        assert!((pose.grad() - expected).abs().max().double_value(&[]) < 1e-7);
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
    /// Saved readings must keep each crop's own target, match the hinge reduction and ignore common hand scale.
    #[test]
    fn checkpoint_measurements_follow_the_batch_order_and_calibration() {
        let a = hand();
        let mut b = a;
        b[5][2] += 0.5;
        b[8][1] += 0.6;
        let side = Handedness::Right;
        let target = SinglePoseReference::measure(&a, side).unwrap();
        let other = SinglePoseReference::measure(&b, side).unwrap();
        let segments = [([5, 6], 1.0), ([6, 7], 1.0)];
        let ratios = super::super::ProportionsLoss::new(&segments, 0.25).unwrap();
        let scaled = a.map(|point| point.map(|v| v * 3.0));
        let batch = [(&a, side, &target), (&b, side, &target), (&scaled, side, &target)];
        let readings = measure_single_pose(&batch, Some(&ratios)).unwrap();
        assert!(readings[0].alignment_rms_mm < 1e-5 && readings[1].alignment_rms_mm > 1.0);
        assert!(readings[2].alignment_rms_mm < 1e-3);
        assert!(readings[0].pose_rms_degrees < 1e-4 && readings[1].pose_rms_degrees > 1.0);
        assert!(readings[1].palm_degrees > 1.0);
        assert!((readings[0].proportions_log_rms.unwrap() - readings[2].proportions_log_rms.unwrap()).abs() < 1e-6);
        let same = measure_single_pose(&[(&b, side, &other)], None).unwrap()[0];
        assert!(same.pose_rms_degrees < 1e-4 && same.palm_degrees < 1e-4);
        assert!(same.proportions_log_rms.is_none());
        assert!(same.alignment_rms_mm < 1e-5);
        let points = Tensor::from_slice(b.as_flattened()).view([1, 21, 3]);
        let (_, sideways) = pose_angles(&points, &[side]);
        let expected = hinge_loss(&sideways).double_value(&[]).sqrt().to_degrees();
        assert!((same.sideways_rms_degrees - expected).abs() < 1e-5);
    }
}

/// One crop and its supervision. A baseline target replaces the recording's landmarks for alignment alone.
#[derive(Clone, Copy)]
pub struct SinglePoseExample<'a> {
    pub crop: &'a TrainingCrop,
    pub reference: &'a SinglePoseReference,
    /// The crop's saved pre-training hand, when selected for baseline alignment.
    pub baseline_alignment: Option<&'a super::AlignmentTarget>,
    pub orientation: Option<&'a OrientationTarget>,
}

/// Unweighted component means and the scalar sent to AdamW, before one optimizer step.
#[derive(Clone, Copy, Debug, Default)]
pub struct SinglePoseLoss {
    pub pose: f64,
    pub palm: f64,
    pub sideways: f64,
    pub proportions: Option<f64>,
    /// Recording-reference alignment contribution, averaged over every crop in the batch.
    pub alignment: f64,
    /// Saved-hand alignment contribution with the same denominator. Absent if no crop uses its baseline.
    pub baseline_alignment: Option<f64>,
    /// Palm rotation contribution from crops without an explicit orientation share.
    pub orientation: f64,
    /// Contribution from crops with explicit shares, including their multipliers, before the session weight.
    pub selected_orientation: Option<f64>,
    /// Mean squared radians below the lower PIP and DIP limits, before weighting.
    pub flexion_overage: Option<f64>,
    pub total: f64,
}

/// Recording-relative errors for one saved prediction. Angles are in degrees for display.
#[derive(Clone, Copy, Debug)]
pub struct PoseReading {
    pub pose_rms_degrees: f64,
    pub palm_degrees: f64,
    pub sideways_rms_degrees: f64,
    pub proportions_log_rms: Option<f64>,
    /// Root mean squared 3D distance in millimeters after a proper similarity fit.
    pub alignment_rms_mm: f64,
}

/// Measures a batch of saved 3D predictions without taking an optimizer step.
/// Each reference follows its prediction, which may be from a different recording than its neighbors.
pub fn measure_single_pose(
    batch: &[(&[[f32; 3]; LANDMARK_COUNT], Handedness, &SinglePoseReference)],
    proportions: Option<&super::ProportionsLoss>,
) -> Result<Vec<PoseReading>, String> {
    if batch.is_empty() { return Ok(Vec::new()); }
    let xyz: Vec<_> = batch.iter().flat_map(|(points, _, _)| points.as_flattened().iter().copied()).collect();
    let points = Tensor::from_slice(&xyz).view([-1, LANDMARK_COUNT as i64, 3]);
    let sides: Vec<_> = batch.iter().map(|(_, side, _)| *side).collect();
    let (pose, sideways) = pose_angles(&points, &sides);
    let targets: Vec<_> = batch.iter().flat_map(|(_, _, reference)| reference.angles.0).collect();
    let delta = pose - Tensor::from_slice(&targets).view([-1, ANGLE_COUNT as i64]);
    let rms = |angles: Tensor| angles.square().mean_dim(&[1_i64][..], false, Kind::Float).sqrt();
    let angle = rms(delta.sin().atan2(&delta.cos()));
    let bend = rms(sideways);
    let ratios = proportions.map(|fit| fit.errors(&points).sqrt());
    let references: Vec<_> = batch.iter().map(|(_, _, reference)| reference.landmarks).collect();
    let alignment = alignment::errors(&points, &references)?.sqrt() * 1000.0;
    batch.iter().enumerate().map(|(i, (landmarks, _, reference))| {
        let palm = PalmShape::measure(landmarks).and_then(|palm| palm.deviation_degrees(&reference.palm))
            .ok_or_else(|| format!("cannot measure palm in crop {i}"))?;
        let scalar = |t: &Tensor| t.double_value(&[i as i64]);
        let reading = PoseReading {
            pose_rms_degrees: scalar(&angle).to_degrees(),
            palm_degrees: palm,
            sideways_rms_degrees: scalar(&bend).to_degrees(),
            proportions_log_rms: ratios.as_ref().map(scalar),
            alignment_rms_mm: scalar(&alignment),
        };
        if !reading.alignment_rms_mm.is_finite() || !reading.pose_rms_degrees.is_finite() || !reading.sideways_rms_degrees.is_finite()
            || reading.proportions_log_rms.is_some_and(|value| !value.is_finite())
        {
            return Err(format!("non-finite checkpoint measurement in crop {i}"));
        }
        Ok(reading)
    }).collect()
}

/// Chooses whether the lower-limit penalty replaces the usual objective or augments it.
#[derive(Clone, Copy, Debug)]
pub enum FlexionOverageMode {
    /// Use the mean squared overage alone and report the other terms for comparison.
    Only,
    /// Add the raw overage times this coefficient to the usual objective.
    Additional(f64),
}

impl FlexionOverageMode {
    pub fn weight(self) -> f64 {
        match self {
            Self::Only => 1.0,
            Self::Additional(weight) => weight,
        }
    }
}

/// Lower bounds broadcast over the batch, with one PIP/DIP pair per non-thumb finger.
pub(super) struct FlexionOverage {
    lower_bounds: Tensor,
    mode: FlexionOverageMode,
}

impl FlexionOverage {
    fn loss(&self, pose: &Tensor) -> Tensor {
        // The first twelve pose angles are signed MCP, PIP and DIP bends from index to pinky.
        // Include all eight hinges in the denominator, even when only one bends too far backward.
        let hinges = pose.narrow(1, 0, 12).view([-1, 4, 3]).narrow(2, 1, 2);
        (&self.lower_bounds - hinges).relu().square().mean(Kind::Float)
    }
}

impl FineTuner {
    /// Penalizes only flexion below the supplied signed limits on single-pose crops.
    /// Supply one [PIP, DIP] pair in radians for each finger from index to pinky.
    pub fn with_flexion_overage(mut self, lower_bounds: [[f32; 2]; 4], mode: FlexionOverageMode) -> Result<Self, String> {
        let weight = mode.weight();
        if !weight.is_finite() || weight <= 0.0 {
            return Err("flexion overage weight must be positive and finite".into());
        }
        if !lower_bounds.as_flattened().iter().all(|angle| angle.is_finite()) {
            return Err("flexion lower bounds must be finite".into());
        }
        let lower_bounds = Tensor::from_slice(lower_bounds.as_flattened()).view([4, 2]);
        self.flexion_overage = Some(FlexionOverage { lower_bounds, mode });
        Ok(self)
    }

    /// Trains on similarity-aligned 3D landmark error.
    pub fn step_single_pose(&mut self, batch: &[(&TrainingCrop, &SinglePoseReference)]) -> Result<f64, String> {
        Ok(self.step_single_pose_with_losses(batch, None)?.total)
    }

    /// Reports the unweighted readings for callers with recording-level supervision alone.
    pub fn step_single_pose_with_losses(
        &mut self, batch: &[(&TrainingCrop, &SinglePoseReference)], proportions: Option<&super::ProportionsLoss>,
    ) -> Result<SinglePoseLoss, String> {
        let examples: Vec<_> = batch.iter().map(|&(crop, reference)| SinglePoseExample { crop, reference, baseline_alignment: None, orientation: None }).collect();
        self.step_reviewed_single_pose(&examples, proportions)
    }

    /// Orientation and optional flexion supervision use the predicted hand before alignment.
    /// Every component uses the full crop count, including crops without an orientation target.
    pub fn step_reviewed_single_pose(
        &mut self, batch: &[SinglePoseExample<'_>], proportions: Option<&super::ProportionsLoss>,
    ) -> Result<SinglePoseLoss, String> {
        if batch.is_empty() { return Err("a single pose batch requires at least one crop".to_owned()); }
        let features: Vec<_> = batch.iter().map(|item| &item.crop.features).collect();
        let sides: Vec<_> = batch.iter().map(|item| item.crop.original_prediction().handedness).collect();
        let targets: Vec<_> = batch.iter().flat_map(|item| item.reference.angles.0).collect();
        let palms: Vec<_> = batch.iter().map(|item| item.reference.palm).collect();
        let points = self.forward(&Tensor::cat(&features, 0));
        let targets_3d: Vec<_> = batch.iter().map(|item| item.baseline_alignment.copied().unwrap_or(item.reference.landmarks)).collect();
        let distances = alignment::errors(&points, &targets_3d)?;
        let baseline: Vec<_> = batch.iter().map(|item| item.baseline_alignment.is_some()).collect();
        let alignment = BatchLoss::from_errors(distances, batch.len() as i64, &baseline, self.baseline_alignment_weight);
        // The original recording sets the metric scale for orientation even on a baseline-aligned crop.
        let marked = batch.iter().enumerate().filter_map(|(index, item)| {
            item.orientation.map(|target| (index, target, item.reference.landmarks.mean_squared_radius()))
        });
        let orientation = orientation::loss(&points, marked)?;
        let mut loss = &alignment.total + &orientation.total * ORIENTATION_WEIGHT;

        // Only the optional lower-limit penalty needs a gradient through the angle measurements.
        let angle_points = if self.flexion_overage.is_some() { points.shallow_clone() } else { points.detach() };
        let (pose, sideways) = pose_angles(&angle_points, &sides);
        let flexion_overage = self.flexion_overage.as_ref().map(|term| {
            let overage = term.loss(&pose);
            loss = match term.mode {
                FlexionOverageMode::Only => overage.shallow_clone(),
                FlexionOverageMode::Additional(weight) => &loss + &overage * weight,
            };
            overage.double_value(&[])
        });
        let points = points.detach();
        let targets = Tensor::from_slice(&targets).view([-1, ANGLE_COUNT as i64]);
        let pose = angle_loss(&pose.detach(), &targets);
        let palm = palm_loss(&points, &palms)?;
        let sideways = hinge_loss(&sideways.detach());
        let ratios = proportions.map(|fit| fit.errors(&points).mean(Kind::Float).double_value(&[]));
        Ok(SinglePoseLoss {
            pose: pose.double_value(&[]),
            palm: palm.double_value(&[]),
            sideways: sideways.double_value(&[]),
            proportions: ratios,
            alignment: alignment.ordinary,
            baseline_alignment: alignment.selected,
            orientation: orientation.ordinary,
            selected_orientation: orientation.selected,
            flexion_overage,
            total: self.optimize(&loss)?,
        })
    }
}

/// Keeps the 22-angle denominator so emphasizing the three wrist rays leaves every other coefficient intact.
fn angle_loss(predictions: &Tensor, targets: &Tensor) -> Tensor {
    // pose_angles orders flexions, spreads, thumb bends, adjacent wrist rays, then the thumb-base angle.
    let mut weights = [1.0_f32; ANGLE_COUNT];
    weights[18..21].fill(6.0);
    let errors = (predictions.cos() - targets.cos()).square();
    (errors * Tensor::from_slice(&weights)).mean(Kind::Float)
}

/// Averages the squared sideways angles in radians over the four PIPs and four DIPs per crop.
/// The target is zero for both directions, independent of any bend in the marked prediction.
fn hinge_loss(sideways: &Tensor) -> Tensor {
    sideways.square().mean(Kind::Float)
}

/// Fits one rotation per crop, then differentiates the residual and the common scale.
/// At the optimum the first derivative with respect to rotation vanishes. Holding the fit
/// fixed avoids differentiating the SVD even when the palm is nearly collinear.
fn palm_loss(points: &Tensor, references: &[PalmShape]) -> Result<Tensor, String> {
    let indices = Tensor::from_slice(&KNUCKLES.map(|i| i as i64));
    let rays = (points.index_select(1, &indices) - points.narrow(1, 0, 1)).flatten(1, 2);
    let normalized = &rays / rays.norm_scalaropt_dim(2.0, [1], true).clamp_min(1e-8);
    let mut views = vec![[0.0_f64; 12]; references.len()];
    let count = views.len() * 12;
    normalized.detach().to_kind(Kind::Double).copy_data(views.as_flattened_mut(), count);
    for (view, reference) in views.iter_mut().zip(references) {
        *view = reference.aligned_target(view).ok_or("cannot align predicted palm with the reference")?;
    }
    let aligned = Tensor::from_slice(views.as_flattened()).view([-1, 12]).to_kind(Kind::Float);
    let chord = (&normalized - aligned).norm_scalaropt_dim(2.0, [1], false);
    Ok(((chord * 0.5).asin() * 2.0).square().mean(Kind::Float))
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

/// Returns the 22 recording-relative angles and eight zero-target hinge angles per crop.
/// Only the first group is averaged on marked frames or compared with recording targets.
fn pose_angles(points: &Tensor, sides: &[Handedness]) -> (Tensor, Tensor) {
    let wrist = points.narrow(1, 0, 1);
    let fingers = points.narrow(1, 5, 16).view([-1, 4, 4, 3]);
    let [mcp, pip, dip, tip] = [0, 1, 2, 3].map(|i| fingers.select(2, i));
    let rays = &mcp - &wrist;
    let proximal = &pip - &mcp;
    let (flexion, sideways) = finger_bends(&rays, &proximal, &(&dip - &pip), &(tip - dip), sides);
    let spread = adjacent_spread(&rays, &proximal);
    let thumb = points.narrow(1, 1, 4) - points.narrow(1, 0, 4);
    let thumb_bends = unsigned_angle(&thumb.narrow(1, 0, 3), &thumb.narrow(1, 1, 3));
    let knuckles = unsigned_angle(&rays.narrow(1, 0, 3), &rays.narrow(1, 1, 3));
    let cmc = points.narrow(1, 1, 1);
    let thumb_base = unsigned_angle(&(wrist - &cmc), &(mcp.narrow(1, 0, 1) - cmc));
    (Tensor::cat(&[flexion, spread, thumb_bends, knuckles, thumb_base], 1), sideways)
}

/// Shares each transported flexion plane between the flexion and sideways measurements.
/// The minimal rotation carrying one bone onto the next transports the bend direction without roll.
fn finger_bends(rays: &Tensor, proximal: &Tensor, middle: &Tensor, distal: &Tensor, sides: &[Handedness]) -> (Tensor, Tensor) {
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
    let mut sideways = Vec::with_capacity(2);
    for (index, bone) in [proximal, middle, distal].into_iter().enumerate() {
        let outgoing = unit(bone);
        let along = dot(&forward, &outgoing);
        let bend = dot(&flexion, &outgoing);
        bends.push(bend.atan2(&along));
        // The proximal segment orients the PIP frame even when the finger fans out at the MCP.
        if index > 0 {
            let lateral = dot(&forward.cross(&flexion, -1), &outgoing);
            let in_plane = Tensor::stack(&[&along, &bend], -1).norm_scalaropt_dim(2.0, [-1], false);
            sideways.push(lateral.atan2(&in_plane));
        }
        if index == 2 { break; }
        // Parallel transport on the unit sphere is equivalent to rotating about forward × outgoing.
        flexion = &flexion - (&forward + &outgoing) * (bend / (along + 1.0)).unsqueeze(-1);
        forward = outgoing;
    }
    // Finger-major order from index to pinky, PIP before DIP within each pair.
    (Tensor::stack(&bends, 2).flatten(1, 2), Tensor::stack(&sideways, 2).flatten(1, 2))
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
