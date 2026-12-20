//! Balances the two reference-pose losses using gradients on the final shared trainable layer.

use tch::{
    Device, Kind, Tensor,
    nn::{self, OptimizerConfig},
};

/// The angle and segment-ratio terms on crops with a reference pose.
pub struct ReferencePoseLoss {
    pub angle_weight: f64,
    pub gradnorm_alpha: Option<f64>,
}

/// Mean raw losses and the weights used for the most recent epoch, ordered angle then ratio.
#[derive(Debug)]
pub struct ReferenceLossEpoch {
    pub losses: [f64; 2],
    pub weights: [f64; 2],
    pub gradient_norms: Option<[f64; 2]>,
}

pub(super) struct ReferenceBalance {
    pub(super) weights: [f64; 2],
    gradnorm: Option<GradNorm>,
    totals: [f64; 2],
    gradient_totals: [f64; 2],
    frames: usize,
}

impl ReferenceBalance {
    pub(super) fn new(config: ReferencePoseLoss, ratio_weight: f64) -> Result<Self, String> {
        let weights = [config.angle_weight, ratio_weight];
        if !config.angle_weight.is_finite() || config.angle_weight <= 0.0 {
            return Err("angle weight must be positive and finite".to_owned());
        }
        let gradnorm = config
            .gradnorm_alpha
            .map(|alpha| GradNorm::new(weights, alpha))
            .transpose()?;
        Ok(Self {
            weights,
            gradnorm,
            totals: [0.0; 2],
            gradient_totals: [0.0; 2],
            frames: 0,
        })
    }

    pub(super) fn observe(
        &mut self,
        terms: [&Tensor; 2],
        layer: [&Tensor; 2],
        frames: usize,
    ) -> Result<(), String> {
        for (index, term) in terms.into_iter().enumerate() {
            self.totals[index] += term.double_value(&[]) * frames as f64;
            if self.gradnorm.is_some() {
                let gradients = Tensor::f_run_backward(&[term], &layer, true, false)
                    .map_err(|error| error.to_string())?;
                let squared_norm: f64 = gradients
                    .iter()
                    .map(|gradient| gradient.square().sum(Kind::Double).double_value(&[]))
                    .sum();
                if !squared_norm.is_finite() {
                    return Err("GradNorm measured a non-finite gradient norm".to_owned());
                }
                self.gradient_totals[index] += squared_norm.sqrt() * frames as f64;
            }
        }
        self.frames += frames;
        Ok(())
    }

    pub(super) fn finish_epoch(&mut self) -> Option<ReferenceLossEpoch> {
        let frames = std::mem::take(&mut self.frames) as f64;
        if frames == 0.0 {
            return None;
        }
        let losses = std::mem::take(&mut self.totals).map(|loss| loss / frames);
        let norms = std::mem::take(&mut self.gradient_totals).map(|norm| norm / frames);
        let report = ReferenceLossEpoch {
            losses,
            weights: self.weights,
            gradient_norms: self.gradnorm.as_ref().map(|_| norms),
        };
        if let Some(gradnorm) = &mut self.gradnorm {
            self.weights = gradnorm.adjust(self.weights, losses, norms);
        }
        Some(report)
    }
}

struct GradNorm {
    alpha: f64,
    weight_sum: f64,
    weights: Tensor,
    optimizer: nn::Optimizer,
    initial_losses: Option<[f64; 2]>,
}

impl GradNorm {
    fn new(weights: [f64; 2], alpha: f64) -> Result<Self, String> {
        if !alpha.is_finite() || alpha < 0.0 {
            return Err("GradNorm alpha must be nonnegative and finite".to_owned());
        }
        let variables = nn::VarStore::new(Device::Cpu);
        let weight_sum = weights.iter().sum::<f64>();
        let weights = variables
            .root()
            .add("weights", Tensor::from_slice(&weights), true);
        let optimizer = nn::Adam::default()
            .build(&variables, 0.025 * weight_sum)
            .map_err(|error| error.to_string())?;
        Ok(Self {
            alpha,
            weight_sum,
            weights,
            optimizer,
            initial_losses: None,
        })
    }

    fn adjust(&mut self, weights: [f64; 2], losses: [f64; 2], norms: [f64; 2]) -> [f64; 2] {
        let initial = self
            .initial_losses
            .get_or_insert(losses.map(|loss| loss.max(1e-12)));
        let progress = [losses[0] / initial[0], losses[1] / initial[1]];
        let mean_progress = (progress[0] + progress[1]) * 0.5;
        if mean_progress <= f64::EPSILON {
            return weights;
        }
        let mean_gradient = (weights[0] * norms[0] + weights[1] * norms[1]) * 0.5;
        // The target is constant for the controller update, as in GradNorm's auxiliary loss.
        let targets =
            progress.map(|fraction| mean_gradient * (fraction / mean_progress).powf(self.alpha));
        let errors =
            (&self.weights * Tensor::from_slice(&norms) - Tensor::from_slice(&targets)).abs();
        self.optimizer.backward_step(&errors.sum(Kind::Double));
        tch::no_grad(|| {
            let positive = self.weights.clamp_min(self.weight_sum * 1e-4);
            self.weights.copy_(
                &(&positive * (self.weight_sum / positive.sum(Kind::Double).double_value(&[]))),
            );
        });
        [
            self.weights.double_value(&[0]),
            self.weights.double_value(&[1]),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equalizes_gradient_norms_at_alpha_zero_with_a_fixed_weight_sum() {
        let mut weights = [1.0, 1.0];
        let mut gradnorm = GradNorm::new(weights, 0.0).unwrap();
        let norms = [1.0, 4.0];
        for _ in 0..200 {
            weights = gradnorm.adjust(weights, [1.0, 1.0], norms);
            assert!((weights.iter().sum::<f64>() - 2.0).abs() < 1e-10);
        }
        assert!((weights[0] * norms[0] - weights[1] * norms[1]).abs() < 0.1);
    }
}
