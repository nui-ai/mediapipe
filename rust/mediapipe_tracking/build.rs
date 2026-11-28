use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const GEOMETRY: &str = "mediapipe/tasks/cc/vision/face_geometry";
const METADATA_TYPE: &str =
    "hand_tracking_mp_lean.tasks.vision.face_geometry.proto.GeometryPipelineMetadata";
const METADATA_FILE: &str = "geometry_pipeline_metadata.binarypb";

#[cfg(feature = "bundled-runtime")]
mod native_build;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let output = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let geometry = root.join(GEOMETRY);
    let schema = geometry.join("proto/geometry_pipeline_metadata.proto");
    let mesh = geometry.join("proto/mesh_3d.proto");
    let metadata = geometry.join("data/geometry_pipeline_metadata_landmarks.pbtxt");
    for input in [&schema, &mesh, &metadata] {
        println!("cargo:rerun-if-changed={}", input.display());
    }

    let protoc = protoc_bin_vendored::protoc_bin_path()?;
    prost_build::Config::new()
        .protoc_executable(&protoc)
        .compile_protos(&[&schema], &[&root])?;
    encode_metadata(&protoc, &root, &schema, &metadata, &output)?;
    #[cfg(feature = "bundled-runtime")]
    native_build::build(&root, &output)?;
    Ok(())
}

/// Encodes the same canonical mesh and landmark weights used by the Bazel target.
fn encode_metadata(
    protoc: &Path,
    root: &Path,
    schema: &Path,
    metadata: &Path,
    output: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let encoded = Command::new(protoc)
        .arg("-I")
        .arg(root)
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
