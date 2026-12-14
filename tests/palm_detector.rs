#![cfg(feature = "bundled-runtime")]

use std::num::NonZeroUsize;

use nui_mediapipe::{
    hand::{HandRect, LandmarkInputSource, LandmarkModel, PalmDetector, Tracker},
    preprocess::RgbImage,
    tflite::{Runtime, bundled_model_root},
};

/// Compares the public palm and landmark stages with the tracker's first frame at a one-hand limit.
#[test]
fn standalone_stages_match_the_trackers_first_pass() {
    let (width, height, stride) = (64, 48, 200);
    let pixels = vec![0; stride * height];
    let image = RgbImage::new(&pixels, width, height, stride).unwrap();
    let mut detector = PalmDetector::new().unwrap();
    let runtime = Runtime::linked();
    let assets = bundled_model_root();
    let mut tracker = Tracker::new(&runtime, assets, 1).unwrap();
    // Zero thresholds let the synthetic frame exercise both models.
    let detected = detector.detect(&image, 0.0, NonZeroUsize::MIN).unwrap();
    let tracked = tracker
        .process_with_given_thresholds(&image, 0.0, 0.0)
        .unwrap();
    assert!(tracked.palm_detection_ran);
    let [detected] = detected.as_slice() else {
        panic!("expected one standalone palm detection");
    };
    let [tracked_palm] = tracked.palm_detections.as_slice() else {
        panic!("expected one palm detection from the tracker");
    };
    let geometry = |rect: HandRect| (rect.center, rect.size, rect.rotation_radians);
    assert_eq!(detected.score, tracked_palm.score);
    assert_eq!(detected.viewport_keypoints, tracked_palm.viewport_keypoints);
    assert_eq!(geometry(detected.detected), geometry(tracked_palm.detected));
    assert_eq!(geometry(detected.oriented), geometry(tracked_palm.oriented));
    assert_eq!(geometry(detected.expanded), geometry(tracked_palm.expanded));

    let mut landmarks = LandmarkModel::new(&runtime, assets).unwrap();
    let hand = landmarks
        .infer_from_convex_quadrilateral(&image, detected.expanded, 0.0)
        .expect("standalone landmark inference should run")
        .expect("expected one standalone hand");
    let [tracked_hand] = tracked.hands.as_slice() else {
        panic!("expected one hand from the tracker");
    };
    assert_eq!(
        tracked_hand.landmark_input_source,
        LandmarkInputSource::PalmDetection { detection_index: 0 }
    );
    assert_eq!(
        hand.landmark_input_source,
        LandmarkInputSource::CallerProvided
    );
    assert_eq!(hand.viewport_landmarks, tracked_hand.viewport_landmarks);
    assert_eq!(hand.object_landmarks, tracked_hand.object_landmarks);
    assert_eq!(
        geometry(hand.landmark_input_rect),
        geometry(tracked_hand.landmark_input_rect)
    );
    let tracked = tracker
        .process_with_given_thresholds(&image, 1.0, 0.0)
        .unwrap();
    assert!(!tracked.palm_detection_ran);
    assert!(tracked.palm_detections.is_empty());
    let [hand] = tracked.hands.as_slice() else {
        panic!("expected one tracked hand");
    };
    assert_eq!(
        hand.landmark_input_source,
        LandmarkInputSource::Tracking { previous_hand_index: 0 }
    );
}

/// Switching a warm tracker to a prepared landmark model makes the next frame start from palm detection.
#[test]
fn changing_the_landmark_model_resets_tracking_crops() {
    let runtime = Runtime::linked();
    let assets = bundled_model_root();
    let bytes = std::fs::read(LandmarkModel::asset_path(assets)).unwrap();
    let model = LandmarkModel::from_tflite_bytes(&runtime, bytes).unwrap();
    let mut tracker = Tracker::with_landmark_model(&runtime, assets, 1, model.clone()).unwrap();
    let pixels = vec![0; 64 * 48 * 3];
    let image = RgbImage::new(&pixels, 64, 48, 64 * 3).unwrap();

    let first = tracker.process_with_given_thresholds(&image, 0.0, 0.0).unwrap();
    assert_eq!(first.hands.len(), 1);
    assert!(!tracker.process_with_given_thresholds(&image, 0.0, 0.0).unwrap().palm_detection_ran);
    tracker.set_landmark_model(model);
    let restarted = tracker.process_with_given_thresholds(&image, 0.0, 0.0).unwrap();
    assert!(restarted.palm_detection_ran);
    assert_eq!(restarted.hands[0].landmark_input_source, first.hands[0].landmark_input_source);
    assert_eq!(restarted.hands[0].viewport_landmarks, first.hands[0].viewport_landmarks);
}
