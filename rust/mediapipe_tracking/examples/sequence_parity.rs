//! Compares Rust trackers with the existing C ABI on the same decoded RGB frame sequence.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::io::{self, Read};
use std::marker::PhantomData;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::time::{Duration, Instant};

use libloading::Library;
use nui_mediapipe::{face, hand, preprocess::RgbImage, tflite::Runtime};

mod reference_abi;
use reference_abi::{face as reference_face, hand as reference_hand};

type Process<T> =
    unsafe extern "C" fn(*mut c_void, *const u8, usize, usize, usize, *mut *mut T) -> c_int;
type Destroy<T> = unsafe extern "C" fn(*mut T);

/// Calls a reference tracker with a live library and automatically destroys both results and tracker.
struct Reference<'lib, T> {
    _library: &'lib Library,
    handle: *mut c_void,
    process: Process<T>,
    destroy: Destroy<T>,
    finalize: unsafe extern "C" fn(*mut c_void) -> c_int,
    error: unsafe extern "C" fn() -> *const c_char,
}

impl<'lib, T> Reference<'lib, T> {
    /// Resolves the compatible legacy ABI and initializes its tracker.
    unsafe fn new<O>(
        library: &'lib Library,
        name: &str,
        major: &str,
        options: O,
        assets: &Path,
    ) -> Result<Self, String> {
        let symbol = |suffix: &str| format!("{name}_tracking_{suffix}");
        let version = unsafe {
            load::<unsafe extern "C" fn() -> *const c_char>(library, &symbol("core_version"))?
        };
        let version = unsafe { CStr::from_ptr(version()) }.to_string_lossy();
        if version.split('.').next() != Some(major) {
            return Err(format!("unexpected {name} reference ABI version {version}"));
        }
        let create = unsafe {
            load::<unsafe extern "C" fn(O, *const c_char) -> *mut c_void>(
                library,
                &symbol("core_create"),
            )?
        };
        let mut reference = Self {
            _library: library,
            handle: std::ptr::null_mut(),
            process: unsafe { load(library, &symbol("core_process"))? },
            destroy: unsafe { load(library, &symbol("result_destroy"))? },
            finalize: unsafe { load(library, &symbol("core_finalize"))? },
            error: unsafe { load(library, &symbol("get_last_error"))? },
        };
        let assets =
            CString::new(assets.as_os_str().as_bytes()).map_err(|error| error.to_string())?;
        reference.handle = unsafe { create(options, assets.as_ptr()) };
        if reference.handle.is_null() {
            return Err(reference.error_message());
        }
        Ok(reference)
    }

    /// Passes a tightly packed RGB frame to the C ABI and borrows the returned allocation.
    fn process(
        &mut self,
        bytes: &[u8],
        width: usize,
        height: usize,
    ) -> Result<ReferenceResult<'_, T>, String> {
        let mut result = std::ptr::null_mut();
        let status = unsafe {
            (self.process)(
                self.handle,
                bytes.as_ptr(),
                width,
                height,
                width * 3,
                &mut result,
            )
        };
        if status != 0 || result.is_null() {
            if !result.is_null() {
                unsafe { (self.destroy)(result) };
            }
            return Err(self.error_message());
        }
        Ok(ReferenceResult {
            data: result,
            destroy: self.destroy,
            _tracker: PhantomData,
        })
    }

    /// Copies the current error from the reference tracker.
    fn error_message(&self) -> String {
        unsafe { CStr::from_ptr((self.error)()) }
            .to_string_lossy()
            .into_owned()
    }
}

impl<T> Drop for Reference<'_, T> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.finalize)(self.handle) };
        }
    }
}

/// A result allocation valid until the tracker-specific C destructor runs.
struct ReferenceResult<'tracker, T> {
    data: *mut T,
    destroy: Destroy<T>,
    _tracker: PhantomData<&'tracker T>,
}

impl<T> ReferenceResult<'_, T> {
    fn get(&self) -> &T {
        unsafe { &*self.data }
    }
}

impl<T> Drop for ReferenceResult<'_, T> {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.data) };
    }
}

/// Resolves a function with its declaration from Core's existing ABI.
unsafe fn load<T: Copy>(library: &Library, symbol: &str) -> Result<T, String> {
    unsafe { library.get::<T>(symbol.as_bytes()) }
        .map(|f| *f)
        .map_err(|error| error.to_string())
}

/// Borrows a C result array for the duration of its checked comparison.
unsafe fn result_slice<T>(
    pointer: *const T,
    length: usize,
    _owner: &impl Sized,
) -> Result<&[T], String> {
    if length == 0 {
        return Ok(&[]);
    }
    if pointer.is_null() || length > isize::MAX as usize / size_of::<T>() {
        return Err("the reference ABI returned an invalid array".into());
    }
    Ok(unsafe { std::slice::from_raw_parts(pointer, length) })
}

/// Reads the video from standard input and reports coordinate, classification and timing parity.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let [_, mode, reference, native, assets, width, height, limit] = args.as_slice() else {
        return Err("usage: sequence_parity <hand|face-base|face-attention> <reference.so> <libnui_tflite.so> <assets> <width> <height> <max-objects>".into());
    };
    let [width, height] = [width.parse::<usize>()?, height.parse::<usize>()?];
    let limit = limit.parse::<u32>()?;
    let assets = Path::new(assets);
    // Both libraries are trusted build outputs supplied by the caller.
    let library = unsafe { Library::new(reference)? };
    let runtime = unsafe { Runtime::load(Path::new(native))? };
    if mode == "hand" {
        let mut reference = unsafe {
            Reference::<reference_hand::HandTrackingResultC>::new(
                &library, "hand", "1", limit, assets,
            )?
        };
        let mut rust = hand::Tracker::new(&runtime, assets, limit as usize)?;
        replay(
            width,
            height,
            &mut reference,
            |image| rust.process(image),
            compare_hands,
        )?;
    } else {
        let attention = match mode.as_str() {
            "face-base" => false,
            "face-attention" => true,
            _ => return Err(format!("invalid tracking mode {mode}").into()),
        };
        let native_options = reference_face::FaceTrackingOptionsC {
            max_faces: limit,
            use_previous_landmarks: 1,
            with_attention: u8::from(attention),
            min_detection_confidence: 0.5,
            min_tracking_confidence: 0.5,
            xnnpack_num_threads: 1,
            estimate_pose: 0,
            vertical_fov_degrees: 63.0,
        };
        let mut reference = unsafe {
            Reference::<reference_face::FaceTrackingResultC>::new(
                &library,
                "face",
                "2",
                &raw const native_options,
                assets,
            )?
        };
        let mut rust = face::Tracker::new(
            &runtime,
            assets,
            face::Options {
                max_faces: limit as usize,
                use_previous_landmarks: true,
                with_attention: attention,
                min_detection_confidence: native_options.min_detection_confidence,
                min_tracking_confidence: native_options.min_tracking_confidence,
                xnnpack_num_threads: native_options.xnnpack_num_threads,
            },
        )?;
        replay(
            width,
            height,
            &mut reference,
            |image| rust.process(image),
            compare_faces,
        )?;
    }
    Ok(())
}

/// Records discrete differences and maximum distances between paired outputs.
#[derive(Default)]
struct Report {
    count_differences: usize,
    detector_differences: usize,
    handedness_differences: usize,
    compared: usize,
    identical_landmarks: usize,
    coordinate_difference: f32,
    metadata_difference: f32,
    palm_diagnostic_difference: f32,
}

/// Feeds the same frames to both trackers with their state retained throughout the sequence.
fn replay<T, U>(
    width: usize,
    height: usize,
    reference: &mut Reference<'_, T>,
    mut run: impl FnMut(&RgbImage<'_>) -> Result<U, String>,
    compare: impl Fn(&T, U, &mut Report) -> Result<(), String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let len = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(3))
        .filter(|&len| len > 0)
        .ok_or("invalid input frame size")?;
    let mut frame = vec![0; len];
    let mut reference_times = Vec::new();
    let mut rust_times = Vec::new();
    let mut report = Report::default();
    let mut input = io::stdin().lock();
    while input.read(&mut frame[..1])? != 0 {
        input.read_exact(&mut frame[1..])?;
        let image = RgbImage::new(&frame, width, height, width * 3)?;
        let start = Instant::now();
        let native = reference.process(&frame, width, height)?;
        reference_times.push(start.elapsed());
        let start = Instant::now();
        let rust = run(&image)?;
        rust_times.push(start.elapsed());
        compare(native.get(), rust, &mut report)?;
    }
    println!(
        "{} frames, {} count differences, {} detector differences, {} handedness differences",
        rust_times.len(),
        report.count_differences,
        report.detector_differences,
        report.handedness_differences
    );
    println!(
        "{} paired results, {} exact landmark sets, max landmark delta {}, max score or ROI delta {}",
        report.compared,
        report.identical_landmarks,
        report.coordinate_difference,
        report.metadata_difference
    );
    println!(
        "Max palm diagnostic delta {}",
        report.palm_diagnostic_difference
    );
    if rust_times.is_empty() {
        return Err("no complete RGB frames".into());
    }
    println!(
        "Median frame times, native {:.3} ms and Rust {:.3} ms",
        median_ms(&mut reference_times),
        median_ms(&mut rust_times)
    );
    if report.count_differences + report.detector_differences + report.handedness_differences > 0 {
        return Err("tracker decisions differed".into());
    }
    Ok(())
}

/// Reports the median process time after discarding up to ten warmup frames.
fn median_ms(times: &mut [Duration]) -> f64 {
    let warmup = 10.min(times.len() - 1);
    let warm = &mut times[warmup..];
    warm.sort_unstable();
    warm[warm.len() / 2].as_secs_f64() * 1e3
}

/// Compares face landmarks, presence, next-frame ROI, and whether detection ran.
fn compare_faces(
    native: &reference_face::FaceTrackingResultC,
    rust: face::FrameResult,
    report: &mut Report,
) -> Result<(), String> {
    report.detector_differences +=
        usize::from((native.face_detector_ran != 0) != rust.face_detector_ran);
    if native.face_count != rust.faces.len() {
        report.count_differences += 1;
        return Ok(());
    }
    let native = unsafe { result_slice(native.faces, native.face_count, native)? };
    for (reference, rust) in native.iter().zip(rust.faces) {
        if reference.landmark_count != rust.landmarks.len() {
            return Err("face landmark counts differed".into());
        }
        let points =
            unsafe { result_slice(reference.landmarks, reference.landmark_count, reference)? };
        let delta = max_delta(
            points.iter().flat_map(|p| [p.x, p.y, p.z]),
            rust.landmarks.into_iter().flatten(),
        )?;
        let rect = rust.rect_from_landmarks;
        let native = &reference.rect_from_landmarks;
        let metadata = max_delta(
            [
                reference.presence_score,
                native.x_center,
                native.y_center,
                native.width,
                native.height,
                native.rotation,
            ],
            [
                rust.presence_score,
                rect.center[0],
                rect.center[1],
                rect.size[0],
                rect.size[1],
                rect.rotation_radians,
            ],
        )?;
        record_pair(report, delta, metadata);
    }
    Ok(())
}

/// Compares ordered hand landmarks, palm count, presence and handedness.
fn compare_hands(
    native: &reference_hand::HandTrackingResultC,
    rust: hand::FrameResult,
    report: &mut Report,
) -> Result<(), String> {
    let count = native.viewport_landmarkss_count;
    report.detector_differences +=
        usize::from(native.detection_details_count != rust.palm_detections.len());
    compare_palm_diagnostics(native, &rust.palm_detections, report)?;
    if count != rust.hands.len() {
        report.count_differences += 1;
        return Ok(());
    }
    if [
        native.object_landmarkss_count,
        native.classificationss_count,
        native.hand_presence_scores_count,
    ] != [count; 3]
    {
        return Err("inconsistent array sizes in the hand reference ABI".into());
    }
    let viewport = unsafe { result_slice(native.viewport_landmarkss, count, native)? };
    let object = unsafe { result_slice(native.object_landmarkss, count, native)? };
    let presence = unsafe { result_slice(native.hand_presence_scores, count, native)? };
    let handedness = unsafe { result_slice(native.classificationss, count, native)? };
    for (index, hand) in rust.hands.into_iter().enumerate() {
        let classification = &handedness[index];
        let labels = unsafe {
            result_slice(
                classification.classification,
                classification.classification_count,
                classification,
            )?
        };
        let [label] = labels else {
            return Err("expected one hand classification".into());
        };
        report.handedness_differences +=
            usize::from(label.index != i32::from(hand.handedness == hand::Handedness::Right));
        let delta = max_delta(
            viewport[index]
                .landmark
                .iter()
                .flat_map(|p| [p.x, p.y, p.z])
                .chain(object[index].landmark.iter().flat_map(|p| [p.x, p.y, p.z])),
            hand.viewport_landmarks
                .into_iter()
                .chain(hand.object_landmarks)
                .flatten(),
        )?;
        let metadata = max_delta(
            [presence[index], label.score],
            [hand.presence_score, hand.handedness_score],
        )?;
        record_pair(report, delta, metadata);
    }
    Ok(())
}

/// Compares the diagnostic rectangles in the current hand ABI's output layout.
fn compare_palm_diagnostics(
    native: &reference_hand::HandTrackingResultC,
    palms: &[hand::PalmDetection],
    report: &mut Report,
) -> Result<(), String> {
    let Some(last) = palms.last() else {
        return Ok(());
    };
    let native = unsafe {
        result_slice(
            native.detection_details,
            native.detection_details_count,
            native,
        )?
    };
    for (reference, palm) in native.iter().zip(palms) {
        if [
            reference.has_detected,
            reference.has_oriented,
            reference.has_expanded,
        ] != [1; 3]
        {
            return Err("the reference ABI omitted a palm rectangle".into());
        }
        // The C++ producer copies the last detection's score and pre-expansion boxes into each record.
        let mut delta = max_delta([reference.palm_detection_score], [last.score])?;
        for (expected, actual) in [
            (&reference.detected, last.detected),
            (&reference.oriented, last.oriented),
            (&reference.expanded, palm.expanded),
        ] {
            delta = delta.max(max_delta(
                [
                    expected.x_center,
                    expected.y_center,
                    expected.width,
                    expected.height,
                    expected.rotation,
                ],
                [
                    actual.center[0],
                    actual.center[1],
                    actual.size[0],
                    actual.size[1],
                    actual.rotation_radians,
                ],
            )?);
        }
        report.palm_diagnostic_difference = report.palm_diagnostic_difference.max(delta);
    }
    Ok(())
}

/// Tracks maxima and the count of exactly matching coordinate sets.
fn record_pair(report: &mut Report, coordinates: f32, metadata: f32) {
    report.compared += 1;
    report.identical_landmarks += usize::from(coordinates == 0.0);
    report.coordinate_difference = report.coordinate_difference.max(coordinates);
    report.metadata_difference = report.metadata_difference.max(metadata);
}

/// Rejects non-finite coordinate or score pairs before computing differences.
fn max_delta(
    a: impl IntoIterator<Item = f32>,
    b: impl IntoIterator<Item = f32>,
) -> Result<f32, String> {
    a.into_iter().zip(b).try_fold(0.0_f32, |largest, (a, b)| {
        if !a.is_finite() || !b.is_finite() {
            return Err("non-finite tracker result".into());
        }
        Ok(largest.max((a - b).abs()))
    })
}
