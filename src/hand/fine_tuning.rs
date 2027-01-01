//! Fine-tunes the metric landmark output of MediaPipe Full on CPU.

mod alignment;
mod angles;
mod gradnorm;
mod model_file;
mod orientation;
mod proportions;
mod palm_shape;
mod single_pose;
mod widened_depthwise;

use std::{num::NonZeroUsize, path::Path};

use tch::{
    Device, Kind, Tensor,
    nn::{self, OptimizerConfig},
};

use crate::{
    preprocess::RgbImage,
    tflite::{Model, Runtime},
};

pub use self::alignment::Reference as AlignmentTarget;
pub use self::angles::{AngleStatistics, ReferencePose, SegmentAngle};
pub use self::orientation::{OrientationTarget, ORIENTATION_WEIGHT};
pub use self::single_pose::{SinglePoseExample, SinglePoseAngles, SinglePoseReference, SinglePoseLoss, PoseReading, measure_single_pose};
use self::gradnorm::ReferenceBalance;
use self::widened_depthwise::ExtraDepthwise;
pub use self::gradnorm::{ReferenceLossEpoch, ReferencePoseLoss};
use self::model_file::ModelFile;
pub use self::proportions::ProportionsLoss;
use super::{Hand, HandRect, LANDMARK_COUNT, LandmarkCrop, LandmarkModel};

const CHANNELS: i64 = 1152;
const SIDE: i64 = 7;
const COORDINATES: i64 = 3 * LANDMARK_COUNT as i64;
const XYZ_SCALE_METERS: f64 = 0.1;

/// The optimizer receives the weighted mean. The plot receives each group's contribution before weighting.
struct BatchLoss {
    total: Tensor,
    ordinary: f64,
    selected: Option<f64>,
}

impl BatchLoss {
    /// Divide both groups by the full crop count, even if only a subset has an error measurement.
    /// Summing each group directly keeps a small contribution accurate when the other dominates.
    fn from_errors(errors: Tensor, crops: i64, selected: &[bool], selected_weight: f64) -> Self {
        if !selected.contains(&true) {
            let total = errors.sum(Kind::Double) / crops as f64;
            return Self { ordinary: total.double_value(&[]), total, selected: None };
        }
        let mask = Tensor::from_slice(selected);
        let mean = |rows: &Tensor| errors.masked_select(rows).sum(Kind::Double) / crops as f64;
        let ordinary = mean(&mask.logical_not());
        let chosen = mean(&mask);
        Self {
            total: &ordinary + &chosen * selected_weight,
            ordinary: ordinary.double_value(&[]),
            selected: Some(chosen.double_value(&[])),
        }
    }
}

/// Holds a crop's fixed features and the original hand prediction used to prepare it.
pub struct TrainingCrop {
    features: Tensor,
    original_landmarks: [[f32; 3]; LANDMARK_COUNT],
    original_prediction: Hand,
}

impl TrainingCrop {
    /// Borrows the original metric landmarks in the crop frame used for training.
    pub fn original_landmarks(&self) -> &[[f32; 3]; LANDMARK_COUNT] {
        &self.original_landmarks
    }

    /// Borrows the original inference result in the same coordinate frames as hand tracking.
    pub fn original_prediction(&self) -> &Hand {
        &self.original_prediction
    }
}

/// Chooses which information is reliable as a loss target for one crop.
#[derive(Clone, Copy)]
pub enum Target {
    /// The original per-image metric XYZ is trusted.
    VerifiedLandmarks,
    /// The crop depicts the shared reference pose.
    ReferenceAngles,
}

/// Applies one source of supervision and one sample weight to a crop in a batch.
pub struct Example<'a> {
    pub crop: &'a TrainingCrop,
    pub target: Target,
    pub weight: f32,
}

/// Sets LibTorch's CPU thread count before the training process runs model operations.
pub fn set_cpu_threads(threads: std::num::NonZeroU16) {
    tch::set_num_threads(i32::from(threads.get()));
}

/// Prepares training crops through a pair of single-threaded TFLite interpreters.
pub struct CropPreparer {
    original: LandmarkModel,
    prefix: Model,
}

impl CropPreparer {
    /// Predicts the original landmarks for a crop that will only be evaluated.
    pub fn infer_original(
        &mut self,
        image: &RgbImage<'_>,
        region: HandRect,
    ) -> Result<Hand, String> {
        self.infer_original_from_crop(&LandmarkCrop::sample(image, region)?)
    }

    /// Predicts the original landmarks using an already sampled crop.
    pub fn infer_original_from_crop(&mut self, crop: &LandmarkCrop) -> Result<Hand, String> {
        self.original
            .infer_from_prepared_crop(crop, 0.0)?
            .ok_or_else(|| "a selected crop must have a usable landmark inference".to_owned())
    }

    /// Samples a selected rectangle once for both original inference and feature extraction.
    pub fn prepare(
        &mut self,
        image: &RgbImage<'_>,
        region: HandRect,
    ) -> Result<TrainingCrop, String> {
        self.prepare_from_crop(&LandmarkCrop::sample(image, region)?)
    }

    /// Extracts the original prediction and frozen features from an already sampled crop.
    pub fn prepare_from_crop(&mut self, crop: &LandmarkCrop) -> Result<TrainingCrop, String> {
        prepare_crop(&mut self.original, &mut self.prefix, crop)
    }
}

/// Chooses the trainable layers and the number of extra depthwise filters feeding the metric head.
/// Each added filter follows the depthwise layer's freeze setting. Its output weights belong to the head.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrainingArchitecture {
    /// Trains the metric landmark head while freezing the shared depthwise convolution.
    MetricHeadOnly,
    /// Trains the final shared depthwise convolution while freezing the metric landmark head.
    DepthwiseOnly,
    /// Trains the final shared depthwise convolution and the metric landmark head.
    DepthwiseAndMetricHead,
    /// Trains the original and added metric weights while keeping all depthwise filters fixed.
    WidenedMetricHeadOnly { extra_channels: NonZeroUsize },
    /// Freezes the entire metric head, including the zero weights on the copied channels.
    /// Only the original shared filters receive a gradient from the metric loss.
    WidenedDepthwiseOnly { extra_channels: NonZeroUsize },
    /// Trains both layers with the given number of extra depthwise outputs feeding the metric head.
    WidenedDepthwiseAndMetricHead { extra_channels: NonZeroUsize },
}

impl TrainingArchitecture {
    /// The channel count used by the widened preset.
    pub const DEFAULT_EXTRA_DEPTHWISE_CHANNELS: NonZeroUsize = NonZeroUsize::new(58).unwrap();

    /// Widening copies at most one additional filter from each original depthwise channel.
    pub const MAX_EXTRA_DEPTHWISE_CHANNELS: usize = CHANNELS as usize;

    /// The same choice applies to the shared convolution and its copied filters.
    fn trains_depthwise(self) -> bool {
        !matches!(self, Self::MetricHeadOnly | Self::WidenedMetricHeadOnly { .. })
    }

    /// Freezing the metric head fixes both the original and added columns of its linear projection.
    fn trains_metric_head(self) -> bool {
        !matches!(self, Self::DepthwiseOnly | Self::WidenedDepthwiseOnly { .. })
    }
}

enum ProportionsSupervision {
    AllCrops(ProportionsLoss),
    ReferenceCrops { proportions: ProportionsLoss, balance: ReferenceBalance },
}

/// Extracts fixed features in TFLite and trains the selected layers in LibTorch.
pub struct FineTuner {
    runtime: Runtime,
    model: ModelFile,
    prefix: Option<Model>,
    depthwise_weight: Tensor,
    depthwise_bias: Tensor,
    head_weight: Tensor,
    head_bias: Tensor,
    extra_depthwise: Option<ExtraDepthwise>,
    optimizer: nn::Optimizer,
    proportions_loss: Option<ProportionsSupervision>,
    baseline_alignment_weight: f64,
}

impl FineTuner {
    /// Loads the bundled graph for training the final depthwise convolution and metric landmark head.
    pub fn new(runtime: &Runtime, assets: &Path, learning_rate: f64) -> Result<Self, String> {
        Self::with_architecture(runtime, assets, learning_rate, TrainingArchitecture::DepthwiseAndMetricHead)
    }

    /// Loads the bundled graph and initializes AdamW for the selected layers and width.
    pub fn with_architecture(
        runtime: &Runtime,
        assets: &Path,
        learning_rate: f64,
        architecture: TrainingArchitecture,
    ) -> Result<Self, String> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err("learning rate must be positive and finite".to_owned());
        }
        let path = assets.join(super::LANDMARK_MODEL);
        let bytes =
            std::fs::read(&path).map_err(|error| format!("reading {}: {error}", path.display()))?;
        let model = ModelFile::new(bytes)?;
        let [depthwise_weight, depthwise_bias, head_weight, head_bias] = model.weights();
        let variables = nn::VarStore::new(Device::Cpu);
        let root = variables.root();
        let extra_depthwise = ExtraDepthwise::for_architecture(&root, &depthwise_weight, &depthwise_bias, &head_weight, architecture)?;
        let train_depthwise = architecture.trains_depthwise();
        let train_head = architecture.trains_metric_head();
        let filters = Tensor::from_slice(&depthwise_weight).view([1, 3, 3, CHANNELS]).permute([3, 0, 1, 2]).contiguous();
        let depthwise_weight = root.add("depthwise_weight", filters, train_depthwise);
        let depthwise_bias = root.add("depthwise_bias", Tensor::from_slice(&depthwise_bias), train_depthwise);
        let head_weight = root.add("head_weight", Tensor::from_slice(&head_weight).view([COORDINATES, CHANNELS]), train_head);
        let head_bias = root.add("head_bias", Tensor::from_slice(&head_bias), train_head);
        let optimizer = nn::AdamW::default()
            .build(&variables, learning_rate)
            .map_err(|error| error.to_string())?;
        Ok(Self {
            runtime: runtime.clone(),
            model,
            prefix: None,
            depthwise_weight,
            depthwise_bias,
            head_weight,
            head_bias,
            extra_depthwise,
            optimizer,
            proportions_loss: None,
            baseline_alignment_weight: 1.0,
        })
    }

    /// Scales the optimizer contribution of crops aligned to their own saved hand.
    /// The reported baseline alignment is the unweighted contribution in squared radians.
    pub fn with_baseline_alignment_weight(mut self, weight: f64) -> Result<Self, String> {
        if !weight.is_finite() || weight <= 0.0 {
            return Err("baseline alignment weight must be positive and finite".into());
        }
        self.baseline_alignment_weight = weight;
        Ok(self)
    }

    /// Uses calibrated segment ratios as the sole supervision for every crop.
    pub fn with_proportions_loss(mut self, loss: ProportionsLoss) -> Self {
        self.proportions_loss = Some(ProportionsSupervision::AllCrops(loss));
        self
    }

    /// Trains reference crops on angles and ratios, and trusted crops on their original XYZ.
    pub fn with_reference_pose_loss(
        mut self,
        proportions: ProportionsLoss,
        config: ReferencePoseLoss,
    ) -> Result<Self, String> {
        let balance = ReferenceBalance::new(config, proportions.weight)?;
        self.proportions_loss = Some(ProportionsSupervision::ReferenceCrops { proportions, balance });
        Ok(self)
    }

    /// Reports reference-pose loss terms and adjusts their weights for the next epoch.
    pub fn finish_reference_loss_epoch(&mut self) -> Option<ReferenceLossEpoch> {
        if let Some(ProportionsSupervision::ReferenceCrops { balance, .. }) = &mut self.proportions_loss {
            balance.finish_epoch()
        } else {
            None
        }
    }

    /// Opens independent interpreters for a worker preparing crops from the bundled checkpoint.
    pub fn crop_preparer(&self) -> Result<CropPreparer, String> {
        Ok(CropPreparer {
            original: LandmarkModel::from_tflite_bytes(
                &self.runtime,
                self.original_tflite().to_vec(),
            )?,
            prefix: self.runtime.open_bytes(self.model.frozen_prefix(), 1)?,
        })
    }

    /// Samples a selected rectangle once for both original inference and feature extraction.
    pub fn prepare(
        &mut self,
        original: &mut LandmarkModel,
        image: &RgbImage<'_>,
        region: HandRect,
    ) -> Result<TrainingCrop, String> {
        prepare_crop(
            original,
            self.prefix()?,
            &LandmarkCrop::sample(image, region)?,
        )
    }

    /// Applies each crop's supervision and updates the trainable layers.
    pub fn step(
        &mut self,
        batch: &[Example<'_>],
        reference: &ReferencePose,
    ) -> Result<f64, String> {
        if batch.is_empty()
            || batch
                .iter()
                .any(|example| !example.weight.is_finite() || example.weight <= 0.0)
        {
            return Err(
                "a training step requires a nonempty batch with positive, finite weights"
                    .to_owned(),
            );
        }
        let features: Vec<_> = batch.iter().map(|example| &example.crop.features).collect();
        let prediction = self.forward(&Tensor::cat(&features, 0));
        let errors = if let Some(ProportionsSupervision::AllCrops(loss)) = &self.proportions_loss {
            loss.errors(&prediction) * loss.weight
        } else {
            let use_reference: Vec<_> = batch.iter()
                .map(|example| matches!(example.target, Target::ReferenceAngles)).collect();
            let reference_frames = use_reference.iter().filter(|&&value| value).count();
            let xyz_errors = xyz_errors(&prediction, batch);
            let reference_mask = (reference_frames != 0).then(|| Tensor::from_slice(&use_reference));
            let supervised_errors = if let Some(use_reference) = &reference_mask {
                let angle = reference.errors(&prediction);
                let pose_errors = if let Some(ProportionsSupervision::ReferenceCrops { proportions, balance }) = &mut self.proportions_loss {
                    let ratio = proportions.errors(&prediction);
                    let [angle_weight, ratio_weight] = balance.weights;
                    let layer = if self.depthwise_weight.requires_grad() {
                        [&self.depthwise_weight, &self.depthwise_bias]
                    } else {
                        [&self.head_weight, &self.head_bias]
                    };
                    balance.observe(
                        [&angle.masked_select(use_reference).mean(Kind::Float),
                         &ratio.masked_select(use_reference).mean(Kind::Float)],
                        layer,
                        reference_frames,
                    )?;
                    angle * angle_weight + ratio * ratio_weight
                } else {
                    angle
                };
                pose_errors.where_self(use_reference, &xyz_errors)
            } else {
                xyz_errors
            };
            reference.add_palm_shape_errors(supervised_errors, &prediction, batch, reference_mask.as_ref())
        };
        let weights: Vec<_> = batch.iter().map(|example| example.weight).collect();
        let loss = (errors * Tensor::from_slice(&weights)).mean(Kind::Float);
        self.optimize(&loss)
    }

    /// Applies one scalar batch loss to the current trainable layers.
    fn optimize(&mut self, loss: &Tensor) -> Result<f64, String> {
        let value = loss.double_value(&[]);
        if !value.is_finite() {
            return Err("fine-tuning loss is not finite".to_owned());
        }
        self.optimizer.backward_step(loss);
        Ok(value)
    }

    fn prefix(&mut self) -> Result<&mut Model, String> {
        match &mut self.prefix {
            Some(prefix) => Ok(prefix),
            slot @ None => Ok(slot.insert(self.runtime.open_bytes(self.model.frozen_prefix(), 1)?)),
        }
    }

    /// Returns raw metric XYZ in the crop coordinate frame.
    fn forward(&self, features: &Tensor) -> Tensor {
        let metric = features
            .conv2d(
                &self.depthwise_weight,
                Some(&self.depthwise_bias),
                [1, 1],
                [1, 1],
                [1, 1],
                CHANNELS,
            )
            .relu6()
            .mean_dim(&[2_i64, 3][..], false, Kind::Float)
            .linear(&self.head_weight, Some(&self.head_bias));
        let metric = match &self.extra_depthwise {
            Some(extra) => metric + extra.metric_correction(features),
            None => metric,
        };
        metric.view([-1, LANDMARK_COUNT as i64, 3])
    }

    /// Borrows the complete landmark model from before any training updates.
    pub fn original_tflite(&self) -> &[u8] {
        self.model.original_bytes()
    }

    /// Opens a complete TFLite inference model using the current float16 export of the trained weights.
    pub fn inference_model(&self, runtime: &Runtime) -> Result<LandmarkModel, String> {
        LandmarkModel::from_tflite_bytes(runtime, self.export_tflite()?)
    }

    /// Returns the complete landmark model with the current trained weights exported as float16.
    pub fn export_tflite(&self) -> Result<Vec<u8>, String> {
        let parameters = [
            self.depthwise_weight.permute([1, 2, 3, 0]).reshape([-1]),
            self.depthwise_bias.reshape([-1]),
            self.head_weight.reshape([-1]),
            self.head_bias.reshape([-1]),
        ]
        .map(|tensor| Vec::<f32>::try_from(&tensor).map_err(|error| error.to_string()));
        let [a, b, c, d] = parameters;
        let model = self.model.with_weights([a?, b?, c?, d?])?;
        match &self.extra_depthwise {
            Some(extra) => extra.export(model),
            None => Ok(model),
        }
    }
}

/// Feeds the sampled crop to both interpreters.
fn xyz_errors(prediction: &Tensor, batch: &[Example<'_>]) -> Tensor {
    let targets: Vec<_> = batch.iter()
        .flat_map(|example| example.crop.original_landmarks.into_iter().flatten())
        .collect();
    let targets = Tensor::from_slice(&targets).view([-1, LANDMARK_COUNT as i64, 3]);
    ((prediction - targets) / XYZ_SCALE_METERS)
        .square()
        .mean_dim(&[1_i64, 2][..], false, Kind::Float)
}

fn prepare_crop(
    original: &mut LandmarkModel,
    prefix: &mut Model,
    crop: &LandmarkCrop,
) -> Result<TrainingCrop, String> {
    let hand = original
        .infer_from_prepared_crop(crop, 0.0)?
        .ok_or_else(|| "a selected crop must have a usable landmark inference".to_owned())?;
    let (sin, cos) = (-crop.region.rotation_radians).sin_cos();
    // The 3D head is trained in the crop frame, before viewport roll is restored.
    let original_landmarks = hand
        .object_landmarks
        .map(|[x, y, z]| [cos * x - sin * y, sin * x + cos * y, z]);
    if !original_landmarks
        .iter()
        .flatten()
        .all(|value| value.is_finite())
    {
        return Err("original inference returned a non-finite metric landmark".to_owned());
    }
    Ok(TrainingCrop {
        features: crop_features(prefix, &crop.input)?,
        original_landmarks,
        original_prediction: hand,
    })
}

/// Extracts one fixed feature tensor before the final depthwise convolution.
fn crop_features(prefix: &mut Model, crop: &[f32]) -> Result<Tensor, String> {
    let [features] = prefix
        .invoke(crop)?
        .try_into()
        .map_err(|_| "expected one frozen feature output".to_owned())?;
    if features.len() != (SIDE * SIDE * CHANNELS) as usize {
        return Err("unexpected shape of the frozen feature output".to_owned());
    }
    Ok(Tensor::from_slice(&features)
        .view([1, SIDE, SIDE, CHANNELS])
        .permute([0, 3, 1, 2]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Reduction;

    /// The same crop and frozen features let both optimizers start with identical predictions.
    #[cfg(feature = "bundled-runtime")]
    fn training_crop(trainer: &FineTuner) -> TrainingCrop {
        let pixels: Vec<_> = (0..224 * 224 * 3).map(|i| ((i * 37 + i / 79) % 256) as u8).collect();
        let image = RgbImage::new(&pixels, 224, 224, 224 * 3).unwrap();
        let rect = HandRect { center: [0.5, 0.5], size: [1.0, 1.0], rotation_radians: 0.0 };
        trainer.crop_preparer().unwrap().prepare(&image, rect).unwrap()
    }

    /// Use the same two-row forward pass as the training step so batch-dependent float rounding
    /// cannot introduce a shape or orientation discrepancy when constructing an exact target.
    #[cfg(feature = "bundled-runtime")]
    fn paired_prediction(trainer: &FineTuner, crop: &TrainingCrop) -> [[f32; 3]; LANDMARK_COUNT] {
        let features = Tensor::cat(&[&crop.features, &crop.features], 0);
        let mut hand = [[0.0_f32; 3]; LANDMARK_COUNT];
        trainer.forward(&features).get(0).copy_data(hand.as_flattened_mut(), LANDMARK_COUNT * 3);
        hand
    }

    /// The optimizer must see a frame-specific rotation even if the shape term can fit it exactly.
    #[cfg(feature = "bundled-runtime")]
    #[test]
    fn a_reviewed_orientation_changes_the_actual_training_step() {
        let runtime = Runtime::linked();
        let assets = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut trainer = FineTuner::new(&runtime, assets, 0.0001).unwrap();
        let crop = training_crop(&trainer);
        let points = paired_prediction(&trainer, &crop);
        let reference = SinglePoseReference::measure(&points, crop.original_prediction().handedness).unwrap();
        let rotated = points.map(|[x, y, z]| [-y, x, z]);
        let target = OrientationTarget::from_recording(&rotated, 0.0).unwrap();
        let batch = [
            SinglePoseExample { crop: &crop, reference: &reference, baseline_alignment: None, orientation: Some(&target) },
            SinglePoseExample { crop: &crop, reference: &reference, baseline_alignment: None, orientation: None },
        ];
        let readings = trainer.step_reviewed_single_pose(&batch, None).unwrap();
        assert!(readings.alignment < 1e-12);
        assert!(readings.orientation > 0.0);
        assert_eq!(readings.total, readings.alignment + readings.orientation);
        let updated = Tensor::from_slice(paired_prediction(&trainer, &crop).as_flattened());
        assert!(updated.isfinite().all().int64_value(&[]) == 1);
        assert!((updated - Tensor::from_slice(points.as_flattened())).abs().max().double_value(&[]) > 1e-7);
    }

    /// The extra weight must reach the selected crop's gradient while the plot receives both raw contributions.
    #[test]
    fn selected_weight_scales_only_the_selected_gradient() {
        for weight in [0.5, 1.0, 3.0] {
            let errors = Tensor::from_slice(&[2.0_f64, 6.0]).set_requires_grad(true);
            let loss = BatchLoss::from_errors(errors.shallow_clone(), 2, &[false, true], weight);
            assert_eq!(loss.ordinary, 1.0);
            assert_eq!(loss.selected, Some(3.0));
            assert_eq!(loss.total.double_value(&[]), (2.0 + weight * 6.0) / 2.0);
            loss.total.backward();
            let gradients = Vec::<f64>::try_from(errors.grad()).unwrap();
            assert_eq!(gradients[0], 0.5);
            assert_eq!(gradients[1], weight * gradients[0]);
        }
    }

    /// A saved hand replaces the shape target only on its own row. Both angular losses ignore its size.
    #[cfg(feature = "bundled-runtime")]
    #[test]
    fn baseline_alignment_replaces_one_target_in_a_mixed_batch() {
        let runtime = Runtime::linked();
        let assets = Path::new(env!("CARGO_MANIFEST_DIR"));
        let weight = 2.5;
        let mut trainer = FineTuner::new(&runtime, assets, 0.0001).unwrap().with_baseline_alignment_weight(weight).unwrap();
        let crop = training_crop(&trainer);
        let hand = paired_prediction(&trainer, &crop);
        let mut marked = hand;
        marked[8][2] += 0.01;
        let reference = SinglePoseReference::measure(&marked, crop.original_prediction().handedness).unwrap();
        let mut saved = hand.map(|[x, y, z]| [-2.0 * y, 2.0 * x, 2.0 * z]);
        saved[8][2] += 0.02;
        let baseline = AlignmentTarget::new(&saved).unwrap();
        let target = OrientationTarget::from_recording(&saved, 0.0).unwrap();

        let ordinary = SinglePoseExample { crop: &crop, reference: &reference, baseline_alignment: None, orientation: Some(&target) };
        let selected = SinglePoseExample { baseline_alignment: Some(&baseline), ..ordinary };
        let mut control = FineTuner::new(&runtime, assets, 0.0001).unwrap();
        let original = control.step_reviewed_single_pose(&[ordinary, ordinary], None).unwrap();
        let mixed = trainer.step_reviewed_single_pose(&[ordinary, selected], None).unwrap();
        assert_eq!(original.baseline_alignment, None);
        assert!(original.alignment > 1e-8);
        assert!((mixed.alignment - original.alignment / 2.0).abs() < 1e-12);
        assert!((mixed.baseline_alignment.unwrap() - original.alignment / 2.0).abs() < 1e-12);
        assert!((mixed.orientation - std::f64::consts::FRAC_PI_2.powi(2)).abs() < 1e-12);
        assert_eq!(mixed.orientation, original.orientation);
        let expected = mixed.alignment + weight * mixed.baseline_alignment.unwrap() + ORIENTATION_WEIGHT * mixed.orientation;
        assert!((mixed.total - expected).abs() < 1e-12);
    }

    /// Checks that each single-layer architecture updates only its selected layer in the exported model.
    #[cfg(feature = "bundled-runtime")]
    #[test]
    fn single_layer_training_exports_only_the_selected_updates() {
        let runtime = Runtime::linked();
        let assets = Path::new(env!("CARGO_MANIFEST_DIR"));
        let features = Tensor::ones([1, CHANNELS, SIDE, SIDE], (Kind::Float, Device::Cpu));
        for (architecture, expected_updates) in [
            (TrainingArchitecture::MetricHeadOnly, [false, false, true, true]),
            (TrainingArchitecture::DepthwiseOnly, [true, true, false, false]),
        ] {
            let mut trainer = FineTuner::with_architecture(&runtime, assets, 0.001, architecture).unwrap();
            let prediction = trainer.forward(&features);
            let target = prediction.detach() + 0.01;
            trainer.optimizer.backward_step(&prediction.mse_loss(&target, Reduction::Mean));

            let [original_filters, original_depthwise_bias, original_head, original_head_bias] = trainer.model.weights();
            let [filters, depthwise_bias, head, head_bias] = ModelFile::new(trainer.export_tflite().unwrap()).unwrap().weights();
            let updated = [
                filters != original_filters,
                depthwise_bias != original_depthwise_bias,
                head != original_head,
                head_bias != original_head_bias,
            ];
            assert_eq!(updated, expected_updates, "exported parameter updates for {architecture:?}");
        }
    }

    /// Checks the unchanged graph and one optimizer update against the earlier Python reconstruction.
    #[test]
    #[cfg_attr(not(feature = "bundled-runtime"), ignore = "set NUI_TEST_TFLITE_LIBRARY for the Python parity test")]
    fn matches_python_forward_and_update() {
        let assets = Path::new(env!("CARGO_MANIFEST_DIR"));
        let runtime = if let Some(library) = std::env::var_os("NUI_TEST_TFLITE_LIBRARY") {
            unsafe { Runtime::load(Path::new(&library)) }.unwrap()
        } else {
            #[cfg(feature = "bundled-runtime")]
            {
                Runtime::linked()
            }
            #[cfg(not(feature = "bundled-runtime"))]
            {
                panic!("set NUI_TEST_TFLITE_LIBRARY or enable bundled-runtime")
            }
        };
        tch::set_num_threads(1);
        let mut trainer = FineTuner::new(&runtime, assets, 0.0001).unwrap();
        let crop: Vec<_> = (0..224 * 224 * 3)
            .map(|i| ((i * 37 + i / 79) % 256) as f32 / 255.0)
            .collect();
        let features = crop_features(trainer.prefix().unwrap(), &crop).unwrap();
        // Generated with the full Python benchmark model, AdamW defaults, and the same crop.
        // The third group rounds only the two updated layers to the export's float16 format.
        let expected: Vec<f32> = include_str!("../../testdata/hand_fine_tuning_python_parity.txt")
            .split_whitespace()
            .map(|value| value.parse().unwrap())
            .collect();
        let initial = trainer.forward(&features).view([COORDINATES]);
        let update_target: Vec<_> = (0..COORDINATES)
            .map(|i| (i % 3 - 1) as f32 * 0.012)
            .collect();
        let target = initial.detach() + Tensor::from_slice(&update_target);
        let initial_error = (&initial - Tensor::from_slice(&expected[..COORDINATES as usize]))
            .abs()
            .max()
            .double_value(&[]);
        assert!(
            initial_error < 0.00001,
            "raw XYZ error before update: {initial_error:e}"
        );
        trainer
            .optimizer
            .backward_step(&initial.mse_loss(&target, Reduction::Mean));
        let updated = trainer.forward(&features).view([COORDINATES]);
        let update_error = (&updated - Tensor::from_slice(&expected[COORDINATES as usize..2 * COORDINATES as usize]))
            .abs()
            .max()
            .double_value(&[]);
        assert!(
            update_error < 0.00002,
            "raw XYZ error after update: {update_error:e}"
        );
        let exported = trainer.inference_model(&runtime).unwrap();
        let [_, _, _, metric] = exported.model.lock().unwrap().invoke(&crop).unwrap().try_into().unwrap();
        let export_error = metric.into_iter().zip(&expected[2 * COORDINATES as usize..])
            .map(|(actual, expected)| (actual - expected).abs()).fold(0.0_f32, f32::max);
        assert!(export_error < 0.00002, "exported raw XYZ error: {export_error:e}");
        eprintln!(
            "Python parity, max XYZ error before {initial_error:e}, after one AdamW update {update_error:e}, and after float16 export {export_error:e}"
        );
    }
}
