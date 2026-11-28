//! Runs MediaPipe's CPU tracking stages with Rust image and tensor processing.

mod detection;
pub mod face;
mod face_landmarks;
pub mod geometry;
pub mod hand;
pub mod preprocess;
mod roi;
pub mod tflite;
