// Copyright 2023 The MediaPipe Authors.
// SPDX-License-Identifier: Apache-2.0

//! Canonical-to-runtime face pose estimated from MediaPipe screen landmarks.
//!
//! Adapts MediaPipe's `geometry_pipeline.cc` and `procrustes_solver.cc` to
//! single-face pose estimation with nalgebra and a cached canonical fit basis.

use nalgebra::{Matrix3, Matrix4, Vector3};
use prost::Message;

/// A single-precision XYZ landmark accepted by the pose estimator.
pub type Landmark = Vector3<f32>;

mod proto {
    include!(concat!(
        env!("OUT_DIR"),
        "/hand_tracking_mp_lean.tasks.vision.face_geometry.proto.rs"
    ));
}

pub const VERTICES: usize = 468;
const ATTENTION_VERTICES: usize = 478;
const MIN_CLOUD_RADIUS: f32 = 1e-3;
const MIN_FIT_VALUE: f32 = 1e-9;

struct WeightedPoint {
    index: usize,
    weighted_source: Vector3<f32>,
    centered_source: Vector3<f32>,
    sqrt_weight: f32,
}

/// Reuses the canonical face's weighted landmarks across independent pose estimates.
pub struct FaceGeometry {
    basis: Vec<WeightedPoint>,
    total_weight: f32,
    source_variation: f32,
}

impl FaceGeometry {
    /// Loads the canonical face shipped with this MediaPipe revision.
    pub fn canonical() -> Result<Self, Box<dyn std::error::Error>> {
        Self::from_metadata(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/geometry_pipeline_metadata.binarypb"
        )))
    }

    /// Loads the canonical face and weights from the existing MediaPipe geometry asset.
    pub fn from_metadata(bytes: &[u8]) -> Result<Self, Box<dyn std::error::Error>> {
        let metadata = proto::GeometryPipelineMetadata::decode(bytes)?;
        if !matches!(
            metadata.input_source(),
            proto::InputSource::Default | proto::InputSource::FaceLandmarkPipeline
        ) {
            return Err("the pose estimator requires landmark-pipeline metadata".into());
        }

        let mesh = metadata.canonical_mesh.ok_or("missing canonical mesh")?;
        let (vertices, remainder) = mesh.vertex_buffer.as_chunks::<5>();
        if vertices.len() != VERTICES || !remainder.is_empty() {
            return Err("expected 468 mesh vertices with XYZ and UV components".into());
        }
        let mut weights = [0.0_f32; VERTICES];
        for entry in metadata.procrustes_landmark_basis {
            let weight = entry.weight();
            let slot = weights
                .get_mut(entry.landmark_id() as usize)
                .ok_or("landmark weight index outside the canonical mesh")?;
            if !weight.is_finite() || weight < 0.0 {
                return Err("landmark weight must be finite and nonnegative".into());
            }
            *slot = weight;
        }

        let mut basis = Vec::new();
        let mut total_weight = 0.0;
        let mut weighted_sum = Vector3::zeros();
        for (index, (vertex, weight)) in vertices.iter().zip(weights).enumerate() {
            if weight == 0.0 {
                continue;
            }
            let source = Vector3::from_column_slice(&vertex[..3]);
            if !source.iter().all(|value| value.is_finite()) {
                return Err("canonical mesh contains non-finite coordinates".into());
            }
            let sqrt_weight = weight.sqrt();
            let weighted_source = source * sqrt_weight;
            total_weight += sqrt_weight * sqrt_weight;
            weighted_sum += weighted_source * sqrt_weight;
            basis.push(WeightedPoint {
                index,
                weighted_source,
                centered_source: Vector3::zeros(),
                sqrt_weight,
            });
        }
        if total_weight <= MIN_FIT_VALUE {
            return Err("total canonical weight is too small".into());
        }

        let center = weighted_sum / total_weight;
        let mut source_variation = 0.0;
        for point in &mut basis {
            point.centered_source = point.weighted_source - center * point.sqrt_weight;
            source_variation += point.centered_source.dot(&point.weighted_source);
        }
        if source_variation <= MIN_FIT_VALUE {
            return Err("canonical point cloud is too small".into());
        }
        Ok(Self {
            basis,
            total_weight,
            source_variation,
        })
    }

    /// Fits the canonical cloud to target points in metric coordinates.
    pub fn fit(&self, targets: &[Landmark]) -> Result<Matrix4<f32>, &'static str> {
        if targets.len() != VERTICES {
            return Err("expected one target per canonical vertex");
        }
        // Removing a common target offset keeps large camera distances from
        // swamping the small differences that determine rotation and scale.
        let target_origin = targets[self.basis[0].index];
        let mut covariance = Matrix3::zeros();
        for point in &self.basis {
            let target = (targets[point.index] - target_origin) * point.sqrt_weight;
            covariance += target * point.centered_source.transpose();
        }
        if covariance.norm() <= MIN_FIT_VALUE || !covariance.iter().all(|x| x.is_finite()) {
            return Err("cross-covariance is too small or non-finite");
        }

        let svd = covariance
            .try_svd(true, true, f32::EPSILON, 128)
            .ok_or("singular value decomposition did not converge")?;
        let mut u = svd.u.expect("requested left singular vectors");
        let v_t = svd.v_t.expect("requested right singular vectors");
        if u.determinant() * v_t.determinant() < 0.0 {
            // The singular values are sorted. Flip the least singular direction
            // to get the closest proper rotation to the unconstrained fit.
            u.column_mut(2).scale_mut(-1.0);
        }
        let rotation = u * v_t;

        let mut correlation = 0.0;
        for point in &self.basis {
            let target = (targets[point.index] - target_origin) * point.sqrt_weight;
            correlation += (rotation * point.centered_source).dot(&target);
        }
        let scale = correlation / self.source_variation;
        if !scale.is_finite() || scale <= MIN_FIT_VALUE {
            return Err("fitted scale is too small or non-finite");
        }
        let scaled_rotation = rotation * scale;
        let mut translation = Vector3::zeros();
        for point in &self.basis {
            let target = (targets[point.index] - target_origin) * point.sqrt_weight;
            translation += (target - scaled_rotation * point.weighted_source) * point.sqrt_weight;
        }

        let mut pose = Matrix4::identity();
        pose.fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&scaled_rotation);
        pose.fixed_view_mut::<3, 1>(0, 3)
            .copy_from(&(target_origin + translation / self.total_weight));
        Ok(pose)
    }

    /// Estimates pose from 468 base or 478 attention points in normalized image coordinates.
    /// A compact landmark cloud yields no pose.
    pub fn estimate(
        &self,
        points: &[Landmark],
        width: i32,
        height: i32,
        vertical_fov: f32,
    ) -> Result<Option<Matrix4<f32>>, &'static str> {
        if !matches!(points.len(), VERTICES | ATTENTION_VERTICES) {
            return Err("expected 468 or 478 face landmarks");
        }
        if width <= 0 || height <= 0 || !(0.0 < vertical_fov && vertical_fov < 180.0) {
            return Err("invalid frame dimensions or field of view");
        }
        let points = &points[..VERTICES];
        if is_too_compact(points) {
            return Ok(None);
        }

        let near_height = 2.0 * (0.5 * (std::f32::consts::PI / 180.0) * vertical_fov).tan();
        let near_width = width as f32 * near_height / height as f32;
        let screen: [Vector3<f32>; VERTICES] = std::array::from_fn(|i| {
            let [x, y, z] = points[i].into();
            Vector3::new(
                x * near_width - 0.5 * near_width,
                (1.0 - y) * near_height - 0.5 * near_height,
                z * near_width,
            )
        });
        let depth_offset = screen.iter().map(|point| point.z).sum::<f32>() / VERTICES as f32;
        let mut metric = screen;
        for point in &mut metric {
            point.z = -point.z;
        }
        let first_scale = self.fit(&metric)?.column(0).norm();

        unproject(&screen, &mut metric, depth_offset, first_scale);
        let second_scale = self.fit(&metric)?.column(0).norm();

        unproject(
            &screen,
            &mut metric,
            depth_offset,
            first_scale * second_scale,
        );
        self.fit(&metric).map(Some)
    }
}

fn is_too_compact(points: &[Vector3<f32>]) -> bool {
    let mut mean_x = 0.0;
    let mut mean_y = 0.0;
    for (i, point) in points.iter().enumerate() {
        mean_x += (point.x - mean_x) / (i + 1) as f32;
        mean_y += (point.y - mean_y) / (i + 1) as f32;
    }
    let mut max_squared_distance = 0.0_f32;
    for point in points {
        let dx = point.x - mean_x;
        let dy = point.y - mean_y;
        max_squared_distance = max_squared_distance.max(dx * dx + dy * dy);
    }
    max_squared_distance.sqrt() <= MIN_CLOUD_RADIUS
}

fn unproject(screen: &[Vector3<f32>], metric: &mut [Vector3<f32>], depth_offset: f32, scale: f32) {
    // The tracker uses a virtual near plane at 1 cm. Depth changes sign when
    // crossing from screen coordinates to right-handed metric coordinates.
    for (point, target) in screen.iter().zip(metric) {
        let depth = (point.z - depth_offset + 1.0) / scale;
        *target = Vector3::new(point.x * depth, point.y * depth, -depth);
    }
}
