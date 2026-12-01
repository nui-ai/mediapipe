//! Decodes anchor-based detector tensors and groups overlapping predictions.

/// Axis-aligned bounding box in normalized image or tensor coordinates.
#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub min: [f32; 2],
    pub size: [f32; 2],
}

impl Bounds {
    /// Builds the box from its two opposing corners.
    pub fn from_corners(min: [f32; 2], max: [f32; 2]) -> Self {
        Self {
            min,
            size: [max[0] - min[0], max[1] - min[1]],
        }
    }

    /// Builds the box from a center and two side lengths.
    pub fn from_center(center: [f32; 2], size: [f32; 2]) -> Self {
        Self {
            min: [center[0] - size[0] * 0.5, center[1] - size[1] * 0.5],
            size,
        }
    }

    pub fn max(self) -> [f32; 2] {
        [self.min[0] + self.size[0], self.min[1] + self.size[1]]
    }

    pub fn center(self) -> [f32; 2] {
        [
            self.min[0] + self.size[0] * 0.5,
            self.min[1] + self.size[1] * 0.5,
        ]
    }

    /// Computes intersection area divided by union area.
    pub fn iou(self, other: Self) -> f32 {
        let [x, y] = self.max();
        let [other_x, other_y] = other.max();
        let width = (x.min(other_x) - self.min[0].max(other.min[0])).max(0.0);
        let height = (y.min(other_y) - self.min[1].max(other.min[1])).max(0.0);
        let intersection = width * height;
        let union = self.size[0] * self.size[1] + other.size[0] * other.size[1] - intersection;
        if union > 0.0 {
            intersection / union
        } else {
            0.0
        }
    }
}

/// A scored detector box and the model's associated keypoints.
#[derive(Clone, Copy, Debug)]
pub struct Detection<const N: usize> {
    pub bounds: Bounds,
    pub keypoints: [[f32; 2]; N],
    pub score: f32,
}

/// Converts the logit used by both presence and detector scores to a probability.
pub fn sigmoid(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
}

/// Generates the centers of the fixed-size unit anchors in detector output order.
pub fn anchor_centers(input_side: usize) -> Vec<[f32; 2]> {
    let mut anchors = Vec::new();
    for (stride, anchors_per_cell) in [(8, 2), (16, 6)] {
        let grid = input_side.div_ceil(stride);
        let grid_size = grid as f32;
        for y in 0..grid {
            for x in 0..grid {
                let center = [(x as f32 + 0.5) / grid_size, (y as f32 + 0.5) / grid_size];
                anchors.extend(std::iter::repeat_n(center, anchors_per_cell));
            }
        }
    }
    anchors
}

/// Decodes the single-class SSD model's XYWH boxes, keypoints and confidence scores.
pub fn decode<const N: usize>(
    outputs: &[Vec<f32>],
    anchors: &[[f32; 2]],
    input_side: f32,
    min_score: f32,
) -> Result<Vec<Detection<N>>, &'static str> {
    let [boxes, logits] = outputs else {
        return Err("expected two detector output tensors");
    };
    let coordinates = 4 + 2 * N;
    if boxes.len() != anchors.len() * coordinates || logits.len() != anchors.len() {
        return Err("unexpected detector output length");
    }
    let detections = boxes
        .chunks_exact(coordinates)
        .zip(logits)
        .zip(anchors)
        .filter_map(|((raw, logit), &[ax, ay])| {
            let score = sigmoid(logit.clamp(-100.0, 100.0));
            if !score.is_finite() || score < min_score {
                return None;
            }
            let (center_x, center_y) = (raw[0] / input_side + ax, raw[1] / input_side + ay);
            let (half_width, half_height) =
                (0.5 * (raw[2] / input_side), 0.5 * (raw[3] / input_side));
            let bounds = Bounds::from_corners(
                [center_x - half_width, center_y - half_height],
                [center_x + half_width, center_y + half_height],
            );
            if !bounds
                .size
                .iter()
                .all(|side| side.is_finite() && *side >= 0.0)
            {
                return None;
            }
            let keypoints = std::array::from_fn(|i| {
                [
                    raw[4 + 2 * i] / input_side + ax,
                    raw[5 + 2 * i] / input_side + ay,
                ]
            });
            Some(Detection {
                bounds,
                keypoints,
                score,
            })
        })
        .collect();
    Ok(detections)
}

/// Keeps the lead score of each overlap group and uses the score-weighted box and keypoints.
pub fn suppress<const N: usize>(
    mut detections: Vec<Detection<N>>,
    limit: usize,
) -> Vec<Detection<N>> {
    detections.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut output = Vec::new();
    while let Some(lead) = detections.first().copied().filter(|_| output.len() < limit) {
        let mut min = [0.0; 2];
        let mut max = [0.0; 2];
        let mut keypoints = [[0.0; 2]; N];
        let mut weight = 0.0;
        detections.retain(|candidate| {
            if lead.bounds.iou(candidate.bounds) <= 0.3 {
                return true;
            }
            let candidate_max = candidate.bounds.max();
            for axis in 0..2 {
                min[axis] += candidate.bounds.min[axis] * candidate.score;
                max[axis] += candidate_max[axis] * candidate.score;
            }
            for (sum, point) in keypoints.iter_mut().zip(candidate.keypoints) {
                for axis in 0..2 {
                    sum[axis] += point[axis] * candidate.score;
                }
            }
            weight += candidate.score;
            false
        });
        if weight == 0.0 {
            output.push(lead);
            break;
        }
        let bounds = Bounds::from_corners(min.map(|v| v / weight), max.map(|v| v / weight));
        let keypoints = keypoints.map(|point| point.map(|v| v / weight));
        output.push(Detection {
            bounds,
            keypoints,
            ..lead
        });
    }
    output
}
