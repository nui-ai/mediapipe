//! Adds depthwise filters over selected frozen channels and feeds their pooled values to the metric head.

use super::{CHANNELS, COORDINATES, TrainingArchitecture, model_file::append_metric_features};
use tch::{Device, Kind, Tensor, nn};

/// Owns the added filters and their connections to the metric head.
pub(super) struct ExtraDepthwise {
    channels: Vec<u32>,
    indices: Tensor,
    filters: Tensor,
    bias: Tensor,
    head: Tensor,
}

impl ExtraDepthwise {
    /// Copies the filters and biases with the largest metric-head weight norms for widened models.
    /// New head columns start at zero so every training mode starts with the same predictions.
    pub(super) fn for_architecture(
        root: &nn::Path<'_>, weights: &[f32], biases: &[f32], head: &[f32], architecture: TrainingArchitecture,
    ) -> Result<Option<Self>, String> {
        use TrainingArchitecture::*;
        let extra_channels = match architecture {
            MetricHeadOnly | DepthwiseOnly | DepthwiseAndMetricHead => return Ok(None),
            WidenedMetricHeadOnly { extra_channels } | WidenedDepthwiseOnly { extra_channels }
            | WidenedDepthwiseAndMetricHead { extra_channels } => extra_channels,
        };
        let channels = CHANNELS as usize;
        if extra_channels.get() > channels {
            return Err(format!("cannot add {extra_channels} depthwise channels when only {channels} original channels can be copied"));
        }
        let mut importance = vec![0.0_f64; channels];
        for row in head.chunks_exact(channels) {
            for (sum, &weight) in importance.iter_mut().zip(row) {
                *sum += f64::from(weight).powi(2);
            }
        }
        let mut ranked: Vec<_> = (0..channels).collect();
        ranked.sort_by(|&a, &b| importance[b].total_cmp(&importance[a]));
        let channels_to_copy = &ranked[..extra_channels.get()];
        let new_filters: Vec<_> = channels_to_copy.iter().copied()
            .flat_map(|channel| (0..9).map(move |position| weights[position * channels + channel]))
            .collect();
        let count = extra_channels.get() as i64;
        let indices: Vec<_> = channels_to_copy.iter().map(|&channel| channel as i64).collect();
        let new_biases: Vec<_> = channels_to_copy.iter().map(|&channel| biases[channel]).collect();
        Ok(Some(Self {
            channels: channels_to_copy.iter().map(|&channel| channel as u32).collect(),
            indices: Tensor::from_slice(&indices),
            filters: root.add("extra_depthwise_filters", Tensor::from_slice(&new_filters).view([count, 1, 3, 3]), architecture.trains_depthwise()),
            bias: root.add("extra_depthwise_bias", Tensor::from_slice(&new_biases), architecture.trains_depthwise()),
            head: root.add("extra_metric_weights", Tensor::zeros([COORDINATES, count], (Kind::Float, Device::Cpu)), architecture.trains_metric_head()),
        }))
    }

    /// Adds the new feature columns of the metric head as a separate linear contribution.
    pub(super) fn metric_correction(&self, features: &Tensor) -> Tensor {
        features.index_select(1, &self.indices)
            .conv2d(&self.filters, Some(&self.bias), [1, 1], [1, 1], [1, 1], self.channels.len() as i64)
            .relu6()
            .mean_dim(&[2_i64, 3][..], false, Kind::Float)
            .linear::<&Tensor>(&self.head, None)
    }

    /// Exports the added filters in TFLite's depthwise filter layout.
    pub(super) fn export(&self, model: Vec<u8>) -> Result<Vec<u8>, String> {
        let to_weights = |tensor: Tensor| Vec::<f32>::try_from(tensor.reshape([-1])).map_err(|err| err.to_string());
        let filters = to_weights(self.filters.permute([1, 2, 3, 0]))?;
        let bias = to_weights(self.bias.shallow_clone())?;
        let head = to_weights(self.head.shallow_clone())?;
        append_metric_features(&model, &self.channels, [&filters, &bias, &head])
    }
}

#[cfg(test)]
mod tests {
    use super::super::{FineTuner, TrainingArchitecture, crop_features};
    use crate::tflite::Runtime;
    use std::{num::NonZeroUsize, path::Path};
    use tch::{Kind, Reduction, Tensor};

    /// Uses the runtime supplied by the caller or linked by the bundled build.
    fn test_runtime() -> Runtime {
        if let Some(library) = std::env::var_os("NUI_TEST_TFLITE_LIBRARY") {
            unsafe { Runtime::load(Path::new(&library)) }.unwrap()
        } else {
            #[cfg(feature = "bundled-runtime")]
            { Runtime::linked() }
            #[cfg(not(feature = "bundled-runtime"))]
            { panic!("set NUI_TEST_TFLITE_LIBRARY") }
        }
    }

    /// Both widened single-layer modes must leave the entire frozen layer exactly as initialized.
    #[test]
    #[cfg_attr(not(feature = "bundled-runtime"), ignore = "requires NUI_TEST_TFLITE_LIBRARY")]
    fn widened_training_freezes_original_and_copied_parameters_together() {
        let runtime = test_runtime();
        let assets = Path::new(env!("CARGO_MANIFEST_DIR"));
        let crop: Vec<_> = (0..224 * 224 * 3).map(|i| ((i * 37 + i / 79) % 256) as f32 / 255.0).collect();
        let extra_channels = NonZeroUsize::new(19).unwrap();
        for (architecture, update_depthwise) in [
            (TrainingArchitecture::WidenedDepthwiseOnly { extra_channels }, true),
            (TrainingArchitecture::WidenedMetricHeadOnly { extra_channels }, false),
        ] {
            let mut trainer = FineTuner::with_architecture(&runtime, assets, 0.001, architecture).unwrap();
            let features = crop_features(trainer.prefix().unwrap(), &crop).unwrap();
            let extra = trainer.extra_depthwise.as_ref().unwrap();
            let depthwise = [&trainer.depthwise_weight, &trainer.depthwise_bias, &extra.filters, &extra.bias];
            let head = [&trainer.head_weight, &trainer.head_bias, &extra.head];
            assert!(depthwise.iter().all(|tensor| tensor.requires_grad() == update_depthwise));
            assert!(head.iter().all(|tensor| tensor.requires_grad() != update_depthwise));
            let frozen: &[&Tensor] = if update_depthwise { &head } else { &depthwise };
            let before: Vec<_> = frozen.iter().map(|parameter| parameter.copy()).collect();

            let prediction = trainer.forward(&features);
            let target = prediction.detach() + 0.01;
            trainer.optimizer.backward_step(&prediction.mse_loss(&target, Reduction::Mean));
            for (parameter, saved) in frozen.iter().zip(&before) {
                assert!(parameter.equal(saved), "{architecture:?} changed a frozen parameter");
            }
            if update_depthwise {
                assert!(trainer.depthwise_weight.grad().abs().max().double_value(&[]) > 0.0);
                assert_eq!(extra.filters.grad().abs().max().double_value(&[]), 0.0);
            } else {
                assert!(trainer.head_weight.grad().abs().max().double_value(&[]) > 0.0);
                assert!(extra.head.abs().max().double_value(&[]) > 0.0);
            }
        }
    }

    /// Preserves the baseline and exports the learned metric contribution at the preset and a custom width.
    #[test]
    #[cfg_attr(not(feature = "bundled-runtime"), ignore = "requires NUI_TEST_TFLITE_LIBRARY")]
    fn widened_filters_preserve_baseline_and_learn_in_the_exported_graph() {
        let runtime = test_runtime();
        for extra_channels in [NonZeroUsize::new(29).unwrap(), TrainingArchitecture::DEFAULT_EXTRA_DEPTHWISE_CHANNELS] {
            verify_widened_training(&runtime, extra_channels);
        }
    }

    /// Checks the extra filters, gradients, and TFLite inference for one selected width.
    fn verify_widened_training(runtime: &Runtime, extra_channels: NonZeroUsize) {
        let assets = Path::new(env!("CARGO_MANIFEST_DIR"));
        let architecture = TrainingArchitecture::WidenedDepthwiseAndMetricHead { extra_channels };
        let mut trainer = FineTuner::with_architecture(runtime, assets, 0.001, architecture).unwrap();
        let extra = trainer.extra_depthwise.as_ref().unwrap();
        let count = extra_channels.get() as i64;
        assert_eq!(extra.filters.size(), [count, 1, 3, 3]);
        assert_eq!(extra.head.size(), [super::COORDINATES, count]);
        let crop: Vec<_> = (0..224 * 224 * 3).map(|i| ((i * 37 + i / 79) % 256) as f32 / 255.0).collect();
        let infer = |model: Vec<u8>| runtime.open_bytes(model, 1).unwrap().invoke(&crop).unwrap();
        let original = infer(trainer.original_tflite().to_vec());
        let widened = infer(trainer.export_tflite().unwrap());
        for (before, after) in original.iter().zip(&widened) {
            assert_eq!(before.len(), after.len());
            let error = before.iter().zip(after).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
            assert!(error < 2e-5, "widened baseline output error {error}");
        }

        let features = crop_features(trainer.prefix().unwrap(), &crop).unwrap();
        let target = trainer.forward(&features).detach() + 0.01;
        let step = |trainer: &mut FineTuner| {
            let loss = trainer.forward(&features).mse_loss(&target, Reduction::Mean);
            trainer.optimizer.backward_step(&loss);
        };
        step(&mut trainer);
        let extra = trainer.extra_depthwise.as_ref().unwrap();
        assert_eq!(extra.filters.grad().abs().sum(Kind::Float).double_value(&[]), 0.0);
        assert!(extra.head.abs().sum(Kind::Float).double_value(&[]) > 0.0);
        step(&mut trainer);
        assert!(trainer.extra_depthwise.as_ref().unwrap().filters.grad().abs().sum(Kind::Float).double_value(&[]) > 0.0);

        let actual = infer(trainer.export_tflite().unwrap());
        // Compare identical parameters after the export's float16 rounding.
        let extra = trainer.extra_depthwise.as_mut().unwrap();
        tch::no_grad(|| {
            for parameter in [
                &mut trainer.depthwise_weight, &mut trainer.depthwise_bias, &mut trainer.head_weight,
                &mut trainer.head_bias, &mut extra.filters, &mut extra.bias, &mut extra.head,
            ] {
                parameter.copy_(&parameter.to_kind(Kind::Half).to_kind(Kind::Float));
            }
        });
        let metric = Tensor::from_slice(&actual[3]);
        let error = (metric - trainer.forward(&features).reshape([-1])).abs().max().double_value(&[]);
        assert!(error < 0.00002, "trained export error {error}");
    }
}
