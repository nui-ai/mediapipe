# OpenCV-derived Rust image preprocessing

The rotated crop code in `rust/mediapipe_tracking/src/preprocess.rs` adapts the
following OpenCV 4.10.0 routines for borrowed RGB8 images and float model
tensors. The port preserves the arithmetic and rounding behavior used in the
MediaPipe reference tracker.

| Rust code | OpenCV source | License and notices in this directory |
| --- | --- | --- |
| `Region::corners` | [`RotatedRect::points` in `types.cpp`](https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/types.cpp#L162-L175) | `types.cpp.NOTICE`, `LICENSE` |
| `crop`, `source_coordinates`, and `inverse_transform` | [Perspective transform and image warping in `imgwarp.cpp`](https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/imgwarp.cpp) | `imgwarp.cpp.NOTICE`, `LICENSE` |
| `solve_homography` | [`LUImpl` and `LU64f` in `matrix_decomp.cpp`](https://github.com/opencv/opencv/blob/4.10.0/modules/core/src/matrix_decomp.cpp#L11-L84) | `LICENSE` |
