use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const METADATA_TYPE: &str = "hand_tracking_mp_lean.tasks.vision.face_geometry.proto.GeometryPipelineMetadata";
const METADATA_FILE: &str = "geometry_pipeline_metadata.binarypb";

#[cfg(feature = "bundled-runtime")]
mod tflite_runtime_build;

// The bundled-runtime feature builds the pinned version of the TensorFlow Lite shared library.
// See docs/c-cpp-build-requirement-options-going-forward.md for the pinning and related options.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let output = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let geometry = root.join("assets/face_geometry");
    let schema = geometry.join("geometry_pipeline_metadata.proto");
    let mesh = geometry.join("mesh_3d.proto");
    let metadata = geometry.join("geometry_pipeline_metadata_landmarks.pbtxt");
    for input in [&schema, &mesh, &metadata] {
        println!("cargo:rerun-if-changed={}", input.display());
    }

    let protoc = protoc_bin_vendored::protoc_bin_path()?;
    prost_build::Config::new()
        .protoc_executable(&protoc)
        .compile_protos(&[&schema], &[&geometry])?;
    encode_metadata(&protoc, &geometry, &schema, &metadata, &output)?;
    #[cfg(all(feature = "fine-tuning", target_os = "linux"))]
    {
        // Cargo exposes torch-sys metadata only to its immediate dependents.
        // Forward the directory so Core can set the trainer's runtime search path.
        let lib_dir = std::env::var("DEP_TCH_LIBTORCH_LIB")?;
        println!("cargo::rustc-link-arg=-Wl,-rpath,{lib_dir}");
        println!("cargo::metadata=libtorch_lib_dir={lib_dir}");
    }
    #[cfg(feature = "bundled-runtime")]
    tflite_runtime_build::build(&root, &output)?;
    Ok(())
}

/// Encodes the canonical mesh and landmark weights embedded by the crate.
fn encode_metadata(
    protoc: &Path,
    schema_dir: &Path,
    schema: &Path,
    metadata: &Path,
    output: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let encoded = Command::new(protoc)
        .arg("-I")
        .arg(schema_dir)
        .arg(format!("--encode={METADATA_TYPE}"))
        .arg(schema)
        .stdin(Stdio::from(File::open(metadata)?))
        .output()?;
    if !encoded.status.success() {
        return Err(format!(
            "encoding {}: {}",
            metadata.display(),
            String::from_utf8_lossy(&encoded.stderr)
        )
        .into());
    }
    fs::write(output.join(METADATA_FILE), encoded.stdout)?;
    Ok(())
}
