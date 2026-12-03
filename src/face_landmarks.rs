//! Decodes face mesh tensors and applies attention refinements in MediaPipe vertex order.
//!
//! Adapts the refinement mappings and iris depth rules from MediaPipe's
//! `tensors_to_face_landmarks_with_attention.pbtxt` for direct Rust tensor decoding.

use crate::detection::sigmoid;

pub const INPUT_SIDE: usize = 192;
const MESH_POINTS: usize = 468;

// Maps each attention output point to the canonical mesh index.
#[rustfmt::skip]
const LIPS: [usize; 80] = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    185, 40, 39, 37, 0, 267, 269, 270, 409,
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
    191, 80, 81, 82, 13, 312, 311, 310, 415,
    76, 77, 90, 180, 85, 16, 315, 404, 320, 307, 306,
    184, 74, 73, 72, 11, 302, 303, 304, 408,
    62, 96, 89, 179, 86, 15, 316, 403, 319, 325, 292,
    183, 42, 41, 38, 12, 268, 271, 272, 407,
];
#[rustfmt::skip]
const LEFT_EYE: [usize; 71] = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173,
    130, 25, 110, 24, 23, 22, 26, 112, 243,
    247, 30, 29, 27, 28, 56, 190,
    226, 31, 228, 229, 230, 231, 232, 233, 244,
    113, 225, 224, 223, 222, 221, 189,
    35, 124, 46, 53, 52, 65,
    143, 111, 117, 118, 119, 120, 121, 128, 245,
    156, 70, 63, 105, 66, 107, 55, 193,
];
#[rustfmt::skip]
const RIGHT_EYE: [usize; 71] = [
    263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398,
    359, 255, 339, 254, 253, 252, 256, 341, 463,
    467, 260, 259, 257, 258, 286, 414,
    446, 261, 448, 449, 450, 451, 452, 453, 464,
    342, 445, 444, 443, 442, 441, 413,
    265, 353, 276, 283, 282, 295,
    372, 340, 346, 347, 348, 349, 350, 357, 465,
    383, 300, 293, 334, 296, 336, 285, 417,
];

/// Normalized landmark model output and the presence probability of its region.
pub struct LandmarkOutput {
    pub landmarks: Vec<[f32; 3]>,
    pub presence_score: f32,
}

/// Decodes the base and attention topologies and filters low-presence regions.
pub fn decode(
    outputs: &[Vec<f32>],
    attention: bool,
    face_presence_confidence_threshold: f32,
) -> Result<Option<LandmarkOutput>, &'static str> {
    let (mesh, refinements, presence) = match outputs {
        [mesh, presence] if !attention => (mesh, &[][..], presence),
        [mesh, rest @ .., presence] if attention && rest.len() == 5 => (mesh, rest, presence),
        _ => return Err("unexpected face landmark output tensors"),
    };
    let [logit] = presence.as_slice() else {
        return Err("expected one face presence logit");
    };
    let presence_score = sigmoid(*logit);
    if presence_score < face_presence_confidence_threshold {
        return Ok(None);
    }
    if mesh.len() != MESH_POINTS * 3 {
        return Err("unexpected face mesh tensor length");
    }
    let mut landmarks: Vec<_> = mesh
        .as_chunks::<3>()
        .0
        .iter()
        .map(|point| point.map(normalize))
        .collect();
    if let [lips, left_eye, right_eye, left_iris, right_iris] = refinements {
        for (points, mapping) in [
            (lips, LIPS.as_slice()),
            (left_eye, &LEFT_EYE),
            (right_eye, &RIGHT_EYE),
        ] {
            if points.len() != mapping.len() * 2 {
                return Err("unexpected face refinement tensor length");
            }
            for ([x, y], &i) in points.as_chunks::<2>().0.iter().zip(mapping) {
                [landmarks[i][0], landmarks[i][1]] = [normalize(*x), normalize(*y)];
            }
        }
        append_iris(&mut landmarks, left_iris, &LEFT_EYE[..16])?;
        append_iris(&mut landmarks, right_iris, &RIGHT_EYE[..16])?;
    }
    Ok(Some(LandmarkOutput {
        landmarks,
        presence_score,
    }))
}

/// Converts model coordinates to fractions of the input tensor dimensions.
fn normalize(value: f32) -> f32 {
    value / INPUT_SIDE as f32
}

/// Appends each iris point with the average depth of the corresponding eye outline.
fn append_iris(
    landmarks: &mut Vec<[f32; 3]>,
    iris: &[f32],
    outline: &[usize],
) -> Result<(), &'static str> {
    if iris.len() != 10 {
        return Err("unexpected iris tensor length");
    }
    let sum: f64 = outline.iter().map(|&i| f64::from(landmarks[i][2])).sum();
    let depth = (sum / outline.len() as f64) as f32;
    landmarks.extend(
        iris.as_chunks::<2>()
            .0
            .iter()
            .map(|&[x, y]| [normalize(x), normalize(y), depth]),
    );
    Ok(())
}
