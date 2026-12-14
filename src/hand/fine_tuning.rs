//! Fine-tunes the last depthwise convolution and metric head of MediaPipe Full on CPU.

mod angles;
mod model_file;

use std::path::Path;

use tch::{
    Device, Kind, Tensor,
    nn::{self, OptimizerConfig},
};

use crate::{
    preprocess::RgbImage,
    tflite::{Model, Runtime},
};

pub use self::angles::{AngleStatistics, ReferencePose};
use self::model_file::ModelFile;
use super::{Hand, HandRect, LANDMARK_COUNT, LandmarkCrop, LandmarkModel};

const CHANNELS: i64 = 1152;
const SIDE: i64 = 7;
const COORDINATES: i64 = 3 * LANDMARK_COUNT as i64;
const XYZ_SCALE_METERS: f64 = 0.1;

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
    /// The original metric XYZ is a verified per-image target.
    VerifiedLandmarks,
    /// Only the fixed pose is verified, so use the shared reference angles.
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

/// Runs the frozen layers in TFLite and trains the two remaining layers in LibTorch.
pub struct FineTuner {
    runtime: Runtime,
    model: ModelFile,
    prefix: Option<Model>,
    depthwise_weight: Tensor,
    depthwise_bias: Tensor,
    head_weight: Tensor,
    head_bias: Tensor,
    optimizer: nn::Optimizer,
}

impl FineTuner {
    /// Loads the exact bundled graph, using a fresh AdamW state for the two trainable layers.
    pub fn new(runtime: &Runtime, assets: &Path, learning_rate: f64) -> Result<Self, String> {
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
        let filters = Tensor::from_slice(&depthwise_weight)
            .view([1, 3, 3, CHANNELS])
            .permute([3, 0, 1, 2]);
        let depthwise_weight = root.var_copy("depthwise_weight", &filters);
        let depthwise_bias = root.var_copy("depthwise_bias", &Tensor::from_slice(&depthwise_bias));
        let head_weight = root.var_copy(
            "head_weight",
            &Tensor::from_slice(&head_weight).view([COORDINATES, CHANNELS]),
        );
        let head_bias = root.var_copy("head_bias", &Tensor::from_slice(&head_bias));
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
            optimizer,
        })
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

    /// Applies one weighted XYZ or angle loss per crop and updates the trainable layers.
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
        let xyz_targets: Vec<_> = batch
            .iter()
            .flat_map(|example| example.crop.original_landmarks.into_iter().flatten())
            .collect();
        let xyz_targets = Tensor::from_slice(&xyz_targets).view([-1, LANDMARK_COUNT as i64, 3]);
        let xyz_errors = ((&prediction - xyz_targets) / XYZ_SCALE_METERS)
            .square()
            .mean_dim(&[1_i64, 2][..], false, Kind::Float);
        let angle_errors = reference.errors(&prediction);
        let use_angles: Vec<_> = batch
            .iter()
            .map(|example| matches!(example.target, Target::ReferenceAngles))
            .collect();
        let errors = angle_errors.where_self(&Tensor::from_slice(&use_angles), &xyz_errors);
        let weights: Vec<_> = batch.iter().map(|example| example.weight).collect();
        let loss = (errors * Tensor::from_slice(&weights)).mean(Kind::Float);
        let value = loss.double_value(&[]);
        if !value.is_finite() {
            return Err("fine-tuning loss is not finite".to_owned());
        }
        self.optimizer.backward_step(&loss);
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
        features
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
            .linear(&self.head_weight, Some(&self.head_bias))
            .view([-1, LANDMARK_COUNT as i64, 3])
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
        self.model.with_weights([a?, b?, c?, d?])
    }
}

/// Feeds the sampled crop to both interpreters.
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

    /// Checks the unchanged graph and one optimizer update against the earlier Python reconstruction.
    #[test]
    #[cfg_attr(not(feature = "bundled-runtime"), ignore = "set NUI_TEST_TFLITE_LIBRARY for the native parity test")]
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
