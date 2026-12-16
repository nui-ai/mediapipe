//! Projects landmarks and manages overlap between tracked regions of interest.

use crate::detection::Bounds;
use crate::preprocess::Region;

/// A rotated rectangle in image-normalized coordinates.
#[derive(Clone, Copy, Debug)]
pub struct TrackingRect {
    pub center: [f32; 2],
    pub size: [f32; 2],
    pub rotation_radians: f32,
}

impl TrackingRect {
    /// Rotates an axis-aligned detection rectangle to align its reference keypoints.
    pub fn aligned(
        bounds: Bounds,
        [start, end]: [[f32; 2]; 2],
        dimensions: [f32; 2],
        target_angle: f32,
    ) -> Self {
        let rotation_radians = rotation_between(start, end, dimensions, target_angle);
        Self {
            center: bounds.center(),
            size: bounds.size,
            rotation_radians,
        }
    }

    /// Shifts the center in its rotated frame and expands both sides into a square in pixel coordinates.
    pub fn expanded(self, [width, height]: [f32; 2], scale: f32, shift_y: f32) -> Self {
        let [mut x, mut y] = self.center;
        let [w, h] = self.size;
        let (sin, cos) = self.rotation_radians.sin_cos();
        if shift_y != 0.0 {
            if self.rotation_radians == 0.0 {
                y += h * shift_y;
            } else {
                x += -(height * h * shift_y * sin) / width;
                y += (height * h * shift_y * cos) / height;
            }
        }
        let long_side = (w * width).max(h * height);
        Self {
            center: [x, y],
            size: [long_side / width * scale, long_side / height * scale],
            ..self
        }
    }

    /// Converts normalized dimensions into the pixel coordinates used for crops.
    pub fn in_pixels(self, [width, height]: [f32; 2]) -> Region {
        Region {
            center: [self.center[0] * width, self.center[1] * height],
            size: [self.size[0] * width, self.size[1] * height],
            rotation_radians: self.rotation_radians,
        }
    }

    /// Projects crop-normalized landmarks back into the image viewport.
    pub fn project_landmarks(self, points: &mut [[f32; 3]]) {
        let (sin, cos) = self.rotation_radians.sin_cos();
        let [width, height] = self.size;
        let [cx, cy] = self.center;
        for point in points {
            let [x, y, z] = *point;
            let (x, y) = (x - 0.5, y - 0.5);
            *point = [
                (cos * x - sin * y) * width + cx,
                (sin * x + cos * y) * height + cy,
                z * width,
            ];
        }
    }
}

/// Aligns a direction in viewport pixel coordinates to the configured crop angle.
pub fn rotation_between(
    start: [f32; 2],
    end: [f32; 2],
    [width, height]: [f32; 2],
    target_angle: f32,
) -> f32 {
    let dx = end[0] * width - start[0] * width;
    let dy = end[1] * height - start[1] * height;
    normalize_radians(target_angle - (-dy).atan2(dx))
}

/// Wraps an angle in radians to one turn centered on zero using double-precision constants.
pub fn normalize_radians(angle: f32) -> f32 {
    let angle = f64::from(angle);
    let (pi, tau) = (std::f64::consts::PI, std::f64::consts::TAU);
    (angle - tau * ((angle + pi) / tau).floor()) as f32
}

/// Removes earlier candidates that overlap a later candidate, keeping their data with the surviving rectangles.
pub fn merge_regions<T>(
    candidates: impl IntoIterator<Item = T>,
    rect: impl Fn(&T) -> TrackingRect,
) -> Vec<T> {
    let mut regions = Vec::new();
    for candidate in candidates {
        let current = rect(&candidate);
        let bounds = Bounds::from_center(current.center, current.size);
        regions.retain(|earlier| {
            let earlier = rect(earlier);
            bounds.iou(Bounds::from_center(earlier.center, earlier.size)) <= 0.5
        });
        regions.push(candidate);
    }
    regions
}
