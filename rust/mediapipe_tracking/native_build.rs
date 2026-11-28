use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::{GEOMETRY, METADATA_FILE};

// See mediapipe/liberated/tflite_runtime/README.md#why-we-build-the-pinned-runtime-from-source.
const RUNTIME_PROJECT: &str = "mediapipe/liberated/tflite_runtime";
const LIBRARY: &str = "libnui_tflite.so";

/// Builds the shared runtime and stages the files required by linked tracker applications.
pub(super) fn build(root: &Path, output: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let target = env::var("TARGET")?;
    if !target.contains("linux") || target != env::var("HOST")? {
        return Err(format!("bundled-runtime requires a native Linux build, got {target}").into());
    }
    for input in [
        RUNTIME_PROJECT,
        "mediapipe/liberated/tflite_bridge.cc",
        "mediapipe/examples/desktop/nui_mediapipe_source_provenance.h",
        "mediapipe/util/tflite/operations",
        "mediapipe/modules/palm_detection/palm_detection_full.tflite",
        "mediapipe/modules/hand_landmark/hand_landmark_full.tflite",
        "third_party/org_tensorflow_custom_ops.diff",
        "third_party/licenses/opencv-4.10.0",
        "LICENSE",
    ] {
        println!("cargo:rerun-if-changed={}", root.join(input).display());
    }
    watch_git_revision(root);

    let project = root.join(RUNTIME_PROJECT);
    let build = output.join("native-build");
    let bundle = output.join("tracking_bundle");
    run(
        "configure the tracking runtime",
        Command::new("cmake")
            .arg("-S")
            .arg(&project)
            .arg("-B")
            .arg(&build)
            .args(["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"]),
    )?;
    run(
        "build the tracking runtime",
        Command::new("cmake").arg("--build").arg(&build).args([
            "--target",
            "nui_tflite",
            "--parallel",
            &env::var("NUM_JOBS")?,
        ]),
    )?;
    run(
        "stage the tracking models",
        Command::new("cmake")
            .arg(format!("-DNUI_MODEL_ROOT={}", bundle.display()))
            .arg("-P")
            .arg(project.join("stage_models.cmake")),
    )?;
    run(
        "stage the tracking licenses and source",
        Command::new("cmake")
            .arg("--install")
            .arg(&build)
            .arg("--prefix")
            .arg(&bundle)
            .args(["--component", "nui_tflite_notices"]),
    )?;

    let lib_dir = bundle.join("lib");
    stage_file(&build.join(LIBRARY), &lib_dir.join(LIBRARY))?;
    stage_file(
        &output.join(METADATA_FILE),
        &bundle
            .join(GEOMETRY)
            .join("data/geometry_pipeline_metadata_landmarks.binarypb"),
    )?;
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=nui_tflite");
    println!(
        "cargo:rustc-env=NUI_MEDIAPIPE_MODEL_ROOT={}",
        bundle.display()
    );
    println!("cargo::metadata=lib_dir={}", lib_dir.display());
    println!("cargo::metadata=model_root={}", bundle.display());
    println!("cargo::metadata=source_dir={}", root.display());
    Ok(())
}

/// Reconfigures the native project when the checked-out Git commit changes.
fn watch_git_revision(root: &Path) {
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .args(args)
            .current_dir(root)
            .output()
            .ok()?;
        output
            .status
            .success()
            .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
    };
    let reference = git(&["symbolic-ref", "-q", "HEAD"]);
    for name in ["HEAD", "packed-refs"]
        .into_iter()
        .chain(reference.as_deref())
    {
        if let Some(path) = git(&["rev-parse", "--path-format=absolute", "--git-path", name]) {
            let path = PathBuf::from(path);
            if path.is_file() {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
    }
}

/// Reports the failed build step alongside the native tool's diagnostics.
fn run(step: &str, command: &mut Command) -> Result<(), Box<dyn std::error::Error>> {
    let status = command
        .status()
        .map_err(|error| format!("could not {step}: {error}"))?;
    if !status.success() {
        return Err(format!("could not {step}: {status}").into());
    }
    Ok(())
}

/// Replaces a changed bundle file without modifying mappings held by running applications.
fn stage_file(source: &Path, destination: &Path) -> io::Result<()> {
    let contents = fs::read(source)?;
    match fs::read(destination) {
        Ok(previous) if previous == contents => return Ok(()),
        Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
        _ => {}
    }
    fs::create_dir_all(
        destination
            .parent()
            .expect("bundle file has a parent directory"),
    )?;
    let pending = destination.with_extension("pending");
    fs::write(&pending, contents)?;
    fs::rename(pending, destination)
}
