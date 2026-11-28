//! Exercises the five tracking models from Rust using a supplied native runtime.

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

/// Verifies one candidate artifact, with an optional second library and captured Attention input.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [library, assets, optional @ ..] = args.as_slice() else {
        return Err(usage().into());
    };
    if optional.len() > 2 {
        return Err(usage().into());
    }

    // The paths identify trusted build artifacts supplied by the caller.
    let candidate = unsafe { Runtime::load(Path::new(library))? };
    describe("Candidate", &candidate);
    let reference = optional
        .first()
        .map(|library| unsafe { Runtime::load(Path::new(library)) })
        .transpose()?;
    if let Some(runtime) = &reference {
        describe("Reference", runtime);
    }

    for case in &CASES {
        let model_path = Path::new(assets).join("mediapipe/modules").join(case.file);
        let input = synthetic_input(case);
        let mut model = candidate.open(&model_path, 1, case.attention)?;
        let mut reference_model = reference
            .as_ref()
            .map(|runtime| runtime.open(&model_path, 1, case.attention))
            .transpose()?;
        check_case(case, &input, &mut model, reference_model.as_mut())
            .map_err(|error| format!("{}: {error}", case.name))?;
        if let (true, Some(path)) = (case.attention, optional.get(1)) {
            let captured = read_floats(Path::new(path))?;
            println!("Replaying captured Attention input");
            check_case(case, &captured, &mut model, reference_model.as_mut())?;
        }
    }
    Ok(())
}

fn usage() -> &'static str {
    "usage: tflite-runtime-check <library.so> <asset-root> [<reference.so> [<attention-input.f32>]]"
}

fn describe(label: &str, runtime: &Runtime) {
    let info = runtime.provenance();
    println!(
        "{label} TFLite {} | MediaPipe {} | dirty {:?} | built by Core {}",
        info.tflite_version, info.source_commit, info.source_dirty, info.built_by_core_build_rs
    );
}

/// Creates a deterministic RGB tensor in the model's input range.
fn synthetic_input(case: &Case) -> Vec<f32> {
    let low = if case.side == 128 { -1.0 } else { 0.0 };
    let scale = (1.0 - low) / 255.0;
    (0..case.side * case.side * 3)
        .map(|index| (((index * 73 + index / 29) % 256) as f32).mul_add(scale, low))
        .collect()
}

/// Reads a captured little-endian float32 input tensor.
fn read_floats(path: &Path) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let bytes = std::fs::read(path)?;
    let (values, suffix) = bytes.as_chunks::<4>();
    if !suffix.is_empty() {
        return Err("incomplete float32 input value".into());
    }
    Ok(values.iter().copied().map(f32::from_le_bytes).collect())
}

/// Checks repeated invocation and, when supplied, compares the same input across two builds.
fn check_case(
    case: &Case,
    input: &[f32],
    candidate: &mut Model,
    reference: Option<&mut Model>,
) -> Result<(), String> {
    let first = candidate.invoke(input)?;
    validate(case, &first)?;
    let second = candidate.invoke(input)?;
    if first != second {
        return Err("repeated invocation changed the output".into());
    }
    print!("{}: {} finite tensors", case.name, first.len());
    if let Some(reference) = reference {
        let expected = reference.invoke(input)?;
        validate(case, &expected)?;
        compare(&first, &expected)?;
        print!(
            ", reference median {:.3} ms",
            median(reference, input)?.as_secs_f64() * 1000.0
        );
    }
    println!(
        ", candidate median {:.3} ms",
        median(candidate, input)?.as_secs_f64() * 1000.0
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

/// Compares float values and reports both the numerical delta and exact equality.
fn compare(actual: &[Vec<f32>], expected: &[Vec<f32>]) -> Result<(), String> {
    let mut max_delta = 0.0_f32;
    let mut different_bits = 0;
    let mut outside_tolerance = 0;
    for (a, b) in actual.iter().flatten().zip(expected.iter().flatten()) {
        let delta = (a - b).abs();
        max_delta = max_delta.max(delta);
        different_bits += usize::from(a.to_bits() != b.to_bits());
        outside_tolerance += usize::from(delta > 1e-5 + 1e-5 * b.abs());
    }
    if outside_tolerance != 0 {
        return Err(format!(
            "{outside_tolerance} output values differ beyond tolerance (max delta {max_delta:.8e})"
        ));
    }
    print!(", max delta {max_delta:.8e}, {different_bits} different float encodings");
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
