//! Replays a float32 input against the old C++ runner's attention-model outputs.

use std::path::Path;

use nui_mediapipe::tflite::Runtime;

/// Reads the little-endian float32 files used by the captured model fixtures.
fn read_floats(path: &Path) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let bytes = std::fs::read(path)?;
    let (values, unused) = bytes.as_chunks::<4>();
    if !unused.is_empty() {
        return Err(format!("{} contains a partial f32 value", path.display()).into());
    }
    Ok(values.iter().copied().map(f32::from_le_bytes).collect())
}

/// Compares all attention-model outputs against the C++ reference from the same tensor.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    let [_, library, model, fixture] = args.as_slice() else {
        return Err(
            "usage: attention_parity <libnui_tflite.so> <model.tflite> <fixture-dir>".into(),
        );
    };
    let fixture = Path::new(fixture);
    let input = read_floats(&fixture.join("attention-input.f32"))?;
    // The caller supplies the library built from the same native source tree as the reference.
    let runtime = unsafe { Runtime::load(Path::new(library))? };
    let mut model = runtime.open(Path::new(model), 1, true)?;
    for invocation in 1..=2 {
        let outputs = model.invoke(&input)?;
        if outputs.len() != 7 {
            return Err(format!("expected seven outputs, received {}", outputs.len()).into());
        }
        for (index, output) in outputs.iter().enumerate() {
            let expected = read_floats(&fixture.join(format!("attention-output-{index}.f32")))?;
            if output.len() != expected.len() {
                return Err(format!("output {index} has the wrong number of floats").into());
            }
            let max_error = output
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            println!(
                "invocation {invocation}, output {index}: {} floats, maximum error {max_error}",
                output.len()
            );
            if !output
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits())
            {
                return Err(format!("output {index} differs from the C++ reference").into());
            }
        }
    }
    Ok(())
}
