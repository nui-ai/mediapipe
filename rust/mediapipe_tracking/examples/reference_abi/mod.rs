//! Data layouts used by the historical MediaPipe C++ reference libraries.

pub mod face {
    #[repr(C)]
    pub struct FaceTrackingOptionsC {
        pub max_faces: u32,
        pub use_previous_landmarks: u8,
        pub with_attention: u8,
        pub min_detection_confidence: f32,
        pub min_tracking_confidence: f32,
        pub xnnpack_num_threads: i32,
        pub estimate_pose: u8,
        pub vertical_fov_degrees: f32,
    }

    #[repr(C)]
    pub struct FaceLandmarkC {
        pub x: f32,
        pub y: f32,
        pub z: f32,
        pub visibility: f32,
        pub presence: f32,
    }

    #[repr(C)]
    pub struct FaceRectC {
        pub x_center: f32,
        pub y_center: f32,
        pub width: f32,
        pub height: f32,
        pub rotation: f32,
    }

    /// One column-major canonical-face-to-runtime transform returned by native geometry estimation.
    #[repr(C)]
    pub struct FacePoseTransformC {
        pub canonical_to_runtime_column_major: [f32; 16],
    }

    /// One face result exchanged with face-tracking ABI major 2.
    #[repr(C)]
    pub struct FaceInferenceC {
        pub landmarks: *mut FaceLandmarkC,
        pub landmark_count: libc::size_t,
        pub presence_score: f32,
        pub rect_from_landmarks: FaceRectC,
        pub has_pose_transform: u8,
        pub pose_transform: FacePoseTransformC,
    }

    #[repr(C)]
    pub struct FaceTrackingResultC {
        pub faces: *mut FaceInferenceC,
        pub face_count: libc::size_t,
        pub face_detector_ran: u8,
    }
}

pub mod hand {
    #[repr(C)]
    pub struct LandmarkC {
        pub x: f32,
        pub y: f32,
        pub z: f32,
        pub visibility: f32,
        pub presence: f32,
    }

    pub const NUM_LANDMARKS: usize = 21;

    #[repr(C)]
    pub struct LandmarkListC {
        pub landmark: [LandmarkC; NUM_LANDMARKS],
    }

    #[repr(C)]
    pub struct NormalizedLandmarkC {
        pub x: f32,
        pub y: f32,
        pub z: f32,
        pub visibility: f32,
        pub presence: f32,
    }

    #[repr(C)]
    pub struct NormalizedLandmarkListC {
        pub landmark: [NormalizedLandmarkC; NUM_LANDMARKS],
    }

    #[repr(C)]
    pub struct ClassificationC {
        pub index: i32,
        pub score: f32,
        pub label: *const libc::c_char,
        pub display_name: *const libc::c_char,
    }

    #[repr(C)]
    pub struct ClassificationListC {
        pub classification: *mut ClassificationC,
        pub classification_count: libc::size_t,
    }

    #[repr(C)]
    pub struct RectValuesC {
        pub x_center: f32,
        pub y_center: f32,
        pub width: f32,
        pub height: f32,
        pub rotation: f32,
    }

    #[repr(C)]
    pub struct DetectionDetailsC {
        pub palm_detection_score: f32,
        pub has_detected: u8,
        pub detected: RectValuesC,
        pub has_oriented: u8,
        pub oriented: RectValuesC,
        pub has_expanded: u8,
        pub expanded: RectValuesC,
    }

    #[repr(C)]
    pub struct HandTrackingResultC {
        pub viewport_landmarkss: *mut NormalizedLandmarkListC,
        pub viewport_landmarkss_count: libc::size_t,

        pub object_landmarkss: *mut LandmarkListC,
        pub object_landmarkss_count: libc::size_t,

        pub classificationss: *mut ClassificationListC,
        pub classificationss_count: libc::size_t,

        pub hand_presence_scores: *mut f32,
        pub hand_presence_scores_count: libc::size_t,

        pub hand_rects_from_landmarks: *mut RectValuesC,
        pub hand_rects_from_landmarks_count: libc::size_t,

        pub detection_details: *mut DetectionDetailsC,
        pub detection_details_count: libc::size_t,
    }
}
