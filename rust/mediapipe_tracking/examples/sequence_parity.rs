//! Compares Rust trackers with the existing C ABI on the same decoded RGB frame sequence.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::marker::PhantomData;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::time::{Duration, Instant};

use libloading::Library;
use nui_mediapipe::{face, hand, preprocess::RgbImage, tflite::Runtime};
use serde::Serialize;

mod reference_abi;
mod sequence_report;
use reference_abi::{face as reference_face, hand as reference_hand};
use sequence_report::{Differences, FaceFrame, HandFrame};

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
    let [
        _,
        mode,
        reference,
        native,
        assets,
        width,
        height,
        limit,
        flags @ ..,
    ] = args.as_slice()
    else {
        return Err("usage: sequence_parity <hand|face-base|face-attention> <reference.so> <libnui_tflite.so> <assets> <width> <height> <max-objects> [--report <frames.jsonl>] [--report-only]".into());
    };
    let [width, height] = [width.parse::<usize>()?, height.parse::<usize>()?];
    let limit = limit.parse::<u32>()?;
    let mut report_path = None;
    let mut report_only = false;
    let mut flags = flags.iter();
    while let Some(flag) = flags.next() {
        match flag.as_str() {
            "--report" if report_path.is_none() => {
                report_path = Some(
                    flags
                        .next()
                        .filter(|p| !p.starts_with("--"))
                        .ok_or("--report requires an output path")?,
                );
            }
            "--report-only" => report_only = true,
            _ => return Err(format!("unexpected replay option {flag}").into()),
        }
    }
    let report_file = report_path
        .map(File::create_new)
        .transpose()?
        .map(BufWriter::new);
    let options = ReplayOptions {
        mode,
        width,
        height,
        report_file,
        report_only,
    };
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
            options,
            &mut reference,
            |image| rust.process(image),
            HandFrame::from_native,
            HandFrame::compare,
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
            options,
            &mut reference,
            |image| rust.process(image),
            FaceFrame::from_native,
            FaceFrame::compare,
        )?;
    }
    Ok(())
}

/// Controls input framing, per-frame output and exit status.
struct ReplayOptions<'a> {
    mode: &'a str,
    width: usize,
    height: usize,
    report_file: Option<BufWriter<File>>,
    report_only: bool,
}

/// A zero-based frame index and both sets of inference outputs in JSON Lines.
#[derive(Serialize)]
struct FrameRecord<'a, S> {
    frame_index: usize,
    mode: &'a str,
    different: bool,
    differences: &'a Differences,
    reference: &'a S,
    candidate: &'a S,
}

/// Feeds the same frames to both trackers with their state retained throughout the sequence.
fn replay<T, U, S: From<U> + Serialize>(
    options: ReplayOptions<'_>,
    reference: &mut Reference<'_, T>,
    mut run: impl FnMut(&RgbImage<'_>) -> Result<U, String>,
    capture_reference: impl Fn(&T) -> Result<S, String>,
    compare: impl Fn(&S, &S) -> Differences,
) -> Result<(), Box<dyn std::error::Error>> {
    let ReplayOptions {
        mode,
        width,
        height,
        mut report_file,
        report_only,
    } = options;
    let len = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(3))
        .filter(|&len| len > 0)
        .ok_or("invalid input frame size")?;
    let mut frame = vec![0; len];
    let mut reference_times = Vec::new();
    let mut rust_times = Vec::new();
    let mut report = Differences::default();
    let mut frames_with_differences = 0;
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
        let reference = capture_reference(native.get())?;
        let candidate = S::from(rust);
        let differences = compare(&reference, &candidate);
        let different = differences.different();
        frames_with_differences += usize::from(different);
        if let Some(writer) = &mut report_file {
            serde_json::to_writer(
                &mut *writer,
                &FrameRecord {
                    frame_index: rust_times.len() - 1,
                    mode,
                    different,
                    differences: &differences,
                    reference: &reference,
                    candidate: &candidate,
                },
            )?;
            writer.write_all(b"\n")?;
        }
        report.accumulate(&differences);
    }
    if let Some(writer) = &mut report_file {
        writer.flush()?;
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
    println!(
        "{frames_with_differences} frames with differences, {} landmark count differences, {} non-finite value pairs",
        report.landmark_count_differences, report.non_finite_pairs
    );
    if rust_times.is_empty() {
        return Err("no complete RGB frames".into());
    }
    println!(
        "Median frame times, native {:.3} ms and Rust {:.3} ms",
        median_ms(&mut reference_times),
        median_ms(&mut rust_times)
    );
    if report.failed() && !report_only {
        return Err("tracker comparison failed".into());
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
