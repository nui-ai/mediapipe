//! Samples rotated regions of borrowed RGB images into MediaPipe model tensors.
//!
//! ROI padding adapts `PadRoi` from MediaPipe's `image_to_tensor_utils.cc` to
//! Rust region values. Copyright 2020 The MediaPipe Authors (Apache-2.0).
//!
//! The rotated corner calculation, perspective sampling, and homography solver
//! adapt OpenCV 4.10.0 routines to Rust. Their source references and license
//! notices are in `third_party/licenses/opencv-4.10.0/`.

use nalgebra::{Matrix3, Vector3};

/// Borrows an RGB8 image whose rows may contain trailing padding.
pub struct RgbImage<'a> {
    pixels: &'a [u8],
    width: usize,
    height: usize,
    stride: usize,
}

impl<'a> RgbImage<'a> {
    /// Validates that each row's visible pixels are in the borrowed buffer.
    pub fn new(
        pixels: &'a [u8],
        width: usize,
        height: usize,
        stride: usize,
    ) -> Result<Self, &'static str> {
        let row_bytes = width.checked_mul(3).ok_or("RGB8 row is too wide")?;
        if width == 0 || height == 0 || stride < row_bytes {
            return Err("invalid RGB8 frame dimensions or stride");
        }
        let required = (height - 1)
            .checked_mul(stride)
            .and_then(|start| start.checked_add(row_bytes))
            .ok_or("RGB8 frame is too large")?;
        if pixels.len() < required {
            return Err("RGB8 frame buffer is too short");
        }
        Ok(Self {
            pixels,
            width,
            height,
            stride,
        })
    }

    /// Returns the image dimensions in pixels.
    pub fn size(&self) -> [usize; 2] {
        [self.width, self.height]
    }

    /// Reads an RGB pixel with the configured sampling outside the frame.
    fn pixel(&self, x: i32, y: i32, border: Border) -> [u32; 3] {
        let x_inside = (x as usize) < self.width;
        let y_inside = (y as usize) < self.height;
        if border == Border::Zero && (!x_inside || !y_inside) {
            return [0; 3];
        }
        let x = (x.max(0) as usize).min(self.width - 1);
        let y = (y.max(0) as usize).min(self.height - 1);
        let offset = y * self.stride + x * 3;
        let rgb = &self.pixels[offset..offset + 3];
        [rgb[0], rgb[1], rgb[2]].map(u32::from)
    }
}

/// Rotated region of interest in source pixel coordinates.
#[derive(Clone, Copy)]
pub struct Region {
    pub center: [f32; 2],
    pub size: [f32; 2],
    pub rotation_radians: f32,
}

impl Region {
    /// Uses the full image area before any aspect-ratio expansion.
    pub fn full(image: &RgbImage<'_>) -> Self {
        let size = [image.width as f32, image.height as f32];
        Self {
            center: size.map(|side| side * 0.5),
            size,
            rotation_radians: 0.0,
        }
    }

    /// Expands the smaller dimension so the crop maps to the tensor without stretching.
    pub fn padded(self, [width, height]: [usize; 2]) -> Self {
        self.letterboxed([width, height]).0
    }

    /// Returns the padded crop and each axis's padding as a fraction of one edge.
    pub(crate) fn letterboxed(self, [width, height]: [usize; 2]) -> (Self, [f32; 2]) {
        let ratio = height as f32 / width as f32;
        let [region_width, region_height] = self.size;
        let region_ratio = region_height / region_width;
        let (size, padding) = if ratio > region_ratio {
            (
                [region_width, region_width * ratio],
                [0.0, (1.0 - region_ratio / ratio) * 0.5],
            )
        } else {
            (
                [region_height / ratio, region_height],
                [(1.0 - ratio / region_ratio) * 0.5, 0.0],
            )
        };
        (Self { size, ..self }, padding)
    }

    /// Computes the corner order used by the native rotated crop.
    fn corners(self) -> [[f32; 2]; 4] {
        let [x, y] = self.center;
        let [width, height] = self.size;
        // The C++ crop converts to a float angle in degrees before computing corners.
        let degrees = (f64::from(self.rotation_radians * 180.0) / std::f64::consts::PI) as f32;
        let (sin, cos) = f64::from(degrees).to_radians().sin_cos();
        let a = sin as f32 * 0.5;
        let b = cos as f32 * 0.5;
        let bottom_left = [x - a * height - b * width, y + b * height - a * width];
        let top_left = [x + a * height - b * width, y - b * height - a * width];
        [
            bottom_left,
            top_left,
            [2.0 * x - bottom_left[0], 2.0 * y - bottom_left[1]],
            [2.0 * x - top_left[0], 2.0 * y - top_left[1]],
        ]
    }
}

/// Determines how to sample pixels outside the source frame.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Border {
    Zero,
    Replicate,
}

/// Samples a crop into row-major RGB floats using the native crop's quantized bilinear weights.
pub fn crop(
    image: &RgbImage<'_>,
    region: Region,
    [width, height]: [usize; 2],
    border: Border,
    [low, high]: [f32; 2],
) -> Result<Vec<f32>, &'static str> {
    if width == 0
        || height == 0
        || !region
            .size
            .iter()
            .all(|size| *size > 0.0 && size.is_finite())
        || !region.center.iter().all(|value| value.is_finite())
        || !region.rotation_radians.is_finite()
        || !low.is_finite()
        || !high.is_finite()
        || low >= high
    {
        return Err("invalid model crop");
    }
    let len = width
        .checked_mul(height)
        .and_then(|area| area.checked_mul(3))
        .ok_or("model crop is too large")?;
    let transform =
        inverse_transform(region, width, height).ok_or("model crop transform is singular")?;
    let scale = (high - low) / 255.0;
    let normalized: [f32; 256] = std::array::from_fn(|pixel| (pixel as f32).mul_add(scale, low));
    // Starting each block at the native sampler's origin preserves interpolation ties.
    let block_width = width.min(32 * 32 / height.min(16));
    let mut output = Vec::with_capacity(len);
    for y in 0..height {
        for start in (0..width).step_by(block_width) {
            let origin = transform.column(0) * start as f64
                + transform.column(1) * y as f64
                + transform.column(2);
            for x in 0..block_width.min(width - start) {
                let (sx, sy) = source_coordinates(&transform, &origin, x as f64);
                let (ix, iy) = (sx.div_euclid(32), sy.div_euclid(32));
                let (fx, fy) = (sx.rem_euclid(32) as u32, sy.rem_euclid(32) as u32);
                let upper_left = image.pixel(ix, iy, border);
                let upper_right = image.pixel(ix + 1, iy, border);
                let lower_left = image.pixel(ix, iy + 1, border);
                let lower_right = image.pixel(ix + 1, iy + 1, border);
                for channel in 0..3 {
                    let top = upper_left[channel] * (32 - fx) + upper_right[channel] * fx;
                    let bottom = lower_left[channel] * (32 - fx) + lower_right[channel] * fx;
                    // OpenCV rounds to an RGB8 pixel before it normalizes the tensor.
                    let pixel = (top * (32 - fy) + bottom * fy + 512) / 1024;
                    output.push(normalized[pixel as usize]);
                }
            }
        }
    }
    Ok(output)
}

/// Inverts the fitted pixel-to-tensor homography using the same direction as the native crop.
fn inverse_transform(region: Region, width: usize, height: usize) -> Option<Matrix3<f64>> {
    let output = [
        [0.0, height as f32],
        [0.0, 0.0],
        [width as f32, 0.0],
        [width as f32, height as f32],
    ];
    let mut rows = [[0.0; 9]; 8];
    for (index, ([x, y], [u, v])) in region.corners().into_iter().zip(output).enumerate() {
        let [x64, y64] = [x, y].map(f64::from);
        rows[index] = [
            x64,
            y64,
            1.0,
            0.0,
            0.0,
            0.0,
            f64::from(-x * u),
            f64::from(-y * u),
            f64::from(u),
        ];
        rows[index + 4] = [
            0.0,
            0.0,
            0.0,
            x64,
            y64,
            1.0,
            f64::from(-x * v),
            f64::from(-y * v),
            f64::from(v),
        ];
    }
    let [a, b, c, d, e, f, g, h] = solve_homography(rows)?;
    let determinant = a * (e - f * h) - b * (d - f * g) + c * (d * h - e * g);
    if determinant == 0.0 {
        return None;
    }
    Some(
        Matrix3::new(
            e - f * h,
            c * h - b,
            b * f - c * e,
            f * g - d,
            a - c * g,
            c * d - a * f,
            d * h - e * g,
            b * g - a * h,
            a * e - b * d,
        ) * determinant.recip(),
    )
}

/// Solves the homography with native pivot selection and arithmetic for interpolation ties.
fn solve_homography(mut rows: [[f64; 9]; 8]) -> Option<[f64; 8]> {
    for column in 0..8 {
        let mut pivot = column;
        for row in column + 1..8 {
            if rows[row][column].abs() > rows[pivot][column].abs() {
                pivot = row;
            }
        }
        if rows[pivot][column].abs() < f64::EPSILON * 100.0 {
            return None;
        }
        rows.swap(pivot, column);
        let pivot_row = rows[column];
        let factor = -1.0 / pivot_row[column];
        for row in &mut rows[column + 1..] {
            let coefficient = row[column] * factor;
            for (value, pivot) in row[column + 1..].iter_mut().zip(&pivot_row[column + 1..]) {
                *value += coefficient * pivot;
            }
        }
    }
    let mut solution = [0.0; 8];
    for (column, row) in rows.iter().enumerate().rev() {
        let mut value = row[8];
        for (factor, known) in row[column + 1..8].iter().zip(&solution[column + 1..]) {
            value -= factor * known;
        }
        solution[column] = value / row[column];
    }
    Some(solution)
}

/// Maps a destination pixel onto source coordinates quantized to 1/32 pixel.
fn source_coordinates(m: &Matrix3<f64>, origin: &Vector3<f64>, x: f64) -> (i32, i32) {
    let denominator = origin[2] + m[(2, 0)] * x;
    let scale = if denominator == 0.0 {
        0.0
    } else {
        32.0 / denominator
    };
    let sx = ((origin[0] + m[(0, 0)] * x) * scale).round_ties_even() as i32;
    let sy = ((origin[1] + m[(1, 0)] * x) * scale).round_ties_even() as i32;
    (sx, sy)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks the OpenCV interpolation tie at the start of the second crop block.
    #[test]
    fn padded_crop_matches_native_block_boundary() {
        let (width, height, stride) = (193, 127, 595);
        let mut pixels = vec![9; height * stride];
        for y in 0..height {
            for x in 0..width {
                let offset = y * stride + x * 3;
                let rgb = [x % 2, y % 2, (x + y) % 2].map(|value| (value * 255) as u8);
                pixels[offset..offset + 3].copy_from_slice(&rgb);
            }
        }
        let image = RgbImage::new(&pixels, width, height, stride).unwrap();
        let shape = [128; 2];
        let output = crop(
            &image,
            Region::full(&image).padded(shape),
            shape,
            Border::Zero,
            [0.0, 1.0],
        )
        .unwrap();
        let offset = (22 * 128 + 64) * 3;
        let expected = [128.0, 48.0, 128.0].map(|value| value * (1.0 / 255.0));
        assert_eq!(output[offset..offset + 3], expected);
    }

    #[test]
    fn crop_upsamples_to_512_with_the_selected_border() {
        let pixels = [16, 32, 48, 80, 96, 112, 144, 160, 176, 208, 224, 240];
        let image = RgbImage::new(&pixels, 2, 2, 6).unwrap();
        let region = Region {
            center: [0.5; 2],
            size: [2.0; 2],
            rotation_radians: 0.0,
        };
        let side = 512;

        for (border, expected_edge) in [
            (Border::Zero, [8.0, 16.0, 24.0]),
            (Border::Replicate, [16.0, 32.0, 48.0]),
        ] {
            let output = crop(&image, region, [side; 2], border, [0.0, 255.0]).unwrap();
            assert_eq!(output.len(), side * side * 3);
            let sample = |x, y| {
                let offset = (y * side + x) * 3;
                &output[offset..offset + 3]
            };
            // The center maps halfway between all four source pixels.
            assert_eq!(sample(side / 2, side / 2), [112.0, 128.0, 144.0]);
            assert_eq!(sample(3 * side / 4, 3 * side / 4), [208.0, 224.0, 240.0]);
            // The left edge maps halfway outside the frame at the top source row.
            assert_eq!(sample(0, side / 4), expected_edge);
        }
    }
}
