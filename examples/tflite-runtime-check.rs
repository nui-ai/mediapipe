//! Exercises the five tracking models from Rust using a supplied TensorFlow Lite runtime.

use std::path::Path;
use std::time::{Duration, Instant};

use nui_mediapipe::tflite::{Model, Runtime};

/// Model file, RGB input size, and expected float counts in output order.
struct Case {
    name: &'static str,
    file: &'static str,
    side: usize,
    output_sizes: &'static [usize],
    attention: bool,
}

const CASES: [Case; 5] = [
    Case {
        name: "palm detector",
        file: "palm_detection/palm_detection_full.tflite",
        side: 192,
        output_sizes: &[36_288, 2016],
        attention: false,
    },
    Case {
        name: "hand landmarks",
        file: "hand_landmark/hand_landmark_full.tflite",
        side: 224,
        output_sizes: &[63, 1, 1, 63],
        attention: false,
    },
    Case {
        name: "face detector",
        file: "face_detection/face_detection_short_range.tflite",
        side: 128,
        output_sizes: &[14_336, 896],
        attention: false,
    },
    Case {
        name: "base face landmarks",
        file: "face_landmark/face_landmark.tflite",
        side: 192,
        output_sizes: &[1404, 1],
        attention: false,
    },
    Case {
        name: "Attention face landmarks",
        file: "face_landmark/face_landmark_with_attention.tflite",
        side: 192,
        output_sizes: &[1404, 160, 142, 142, 10, 10, 1],
        attention: true,
    },
];

/// Verifies the supplied runtime with all five staged tracking models.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [library, assets] = args.as_slice() else {
        return Err("usage: tflite-runtime-check <library.so> <asset-root>".into());
    };

    // The paths identify trusted build artifacts supplied by the caller.
    let runtime = unsafe { Runtime::load(Path::new(library))? };
    let info = runtime.provenance();
    println!(
        "TFLite {} | MediaPipe {} | dirty {:?} | built by Core {}",
        info.tflite_version, info.source_commit, info.source_dirty, info.built_by_core_build_rs
    );

    for case in &CASES {
        let model_path = Path::new(assets).join("mediapipe/modules").join(case.file);
        let input = synthetic_input(case);
        let mut model = runtime.open(&model_path, 1, case.attention)?;
        check_case(case, &input, &mut model).map_err(|error| format!("{}: {error}", case.name))?;
    }
    Ok(())
}

/// Creates a deterministic RGB tensor in the model's input range.
fn synthetic_input(case: &Case) -> Vec<f32> {
    let low = if case.side == 128 { -1.0 } else { 0.0 };
    let scale = (1.0 - low) / 255.0;
    (0..case.side * case.side * 3)
        .map(|index| (((index * 73 + index / 29) % 256) as f32).mul_add(scale, low))
        .collect()
}

/// Checks the tensor layout, repeatability, and invocation time for one model.
fn check_case(case: &Case, input: &[f32], model: &mut Model) -> Result<(), String> {
    let first = model.invoke(input)?;
    validate(case, &first)?;
    let second = model.invoke(input)?;
    if first != second {
        return Err("repeated invocation changed the output".into());
    }
    println!(
        "{}: {} finite tensors, median {:.3} ms",
        case.name,
        first.len(),
        median(model, input)?.as_secs_f64() * 1000.0
    );
    Ok(())
}

/// Requires all expected output tensors with their complete finite values.
fn validate(case: &Case, output: &[Vec<f32>]) -> Result<(), String> {
    let actual: Vec<_> = output.iter().map(Vec::len).collect();
    if actual != case.output_sizes {
        return Err(format!(
            "expected output lengths {:?}, got {actual:?}",
            case.output_sizes
        ));
    }
    if output.iter().flatten().any(|value| !value.is_finite()) {
        return Err("output contains non-finite values".into());
    }
    Ok(())
}

/// Times model invocation and tensor copies following initial invocations by the consistency check.
fn median(model: &mut Model, input: &[f32]) -> Result<Duration, String> {
    let mut times = [Duration::ZERO; 15];
    for elapsed in &mut times {
        let start = Instant::now();
        let _ = model.invoke(input)?;
        *elapsed = start.elapsed();
    }
    times.sort_unstable();
    Ok(times[times.len() / 2])
}
