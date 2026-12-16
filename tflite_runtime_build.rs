//! Builds the TensorFlow Lite shared library and copies it and the tracking assets into
//! `tracking_bundle/` under Cargo's build-output directory (`OUT_DIR`).

use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::METADATA_FILE;

// See tflite-runtime/README.md for build instructions and
// docs/c-cpp-build-requirement-options-going-forward.md for the pin and replacement options.
const RUNTIME_PROJECT: &str = "tflite-runtime";
const LIBRARY: &str = "libnui_tflite.so";
// Core loads this relative path from the installed bundle.
const POSE_ASSET: &str =
    "mediapipe/tasks/cc/vision/face_geometry/data/geometry_pipeline_metadata_landmarks.binarypb";

/// Builds the shared runtime and stages the files required by linked tracker applications.
pub(super) fn build(root: &Path, output: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let target = env::var("TARGET")?;
    let host = env::var("HOST")?;
    if !target.contains("linux") || target != host {
        return Err(format!("bundled-runtime requires a Linux target matching the build host, got target {target} and host {host}").into());
    }
    for input in [
        RUNTIME_PROJECT,
        "mediapipe/modules",
        "third_party/org_tensorflow_custom_ops.diff",
        "third_party/licenses/opencv-4.10.0",
        "LICENSE",
    ] {
        println!("cargo:rerun-if-changed={}", root.join(input).display());
    }
    watch_git_revision(root);

    let project = root.join(RUNTIME_PROJECT);
    let build = output.join("tflite-build");
    let bundle = output.join("tracking_bundle");

    let mut configure = Command::new("cmake");
    if let Some(cached_source) = stale_cmake_source(&project, &build)? {
        println!(
            "cargo:warning=The tracking runtime's CMake cache points to '{}'. Running CMake --fresh for '{}'. \
             The build would otherwise fail because CMake rejects a cache configured for a different source directory.",
            cached_source.display(),
            project.display()
        );
        configure.arg("--fresh");
    }
    configure.arg("-S").arg(&project).arg("-B").arg(&build);
    configure.args(["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"]);
    run("configure the tracking runtime", &mut configure)?;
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
    stage_file(&output.join(METADATA_FILE), &bundle.join(POSE_ASSET))?;
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=nui_tflite");
    // Integration test executables use tracking_bundle/lib/ to find the shared library at runtime.
    println!("cargo::rustc-link-arg-tests=-Wl,-rpath,{}", lib_dir.display());
    println!(
        "cargo:rustc-env=NUI_MEDIAPIPE_MODEL_ROOT={}",
        bundle.display()
    );
    println!("cargo::metadata=lib_dir={}", lib_dir.display());
    println!("cargo::metadata=model_root={}", bundle.display());
    println!("cargo::metadata=source_dir={}", root.display());
    Ok(())
}

/// Returns the source directory in CMake's cache when it differs from the current project.
fn stale_cmake_source(project: &Path, build: &Path) -> io::Result<Option<PathBuf>> {
    let cache_path = build.join("CMakeCache.txt");
    let cache = match fs::read_to_string(&cache_path) {
        Ok(cache) => cache,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(io::Error::new(
                error.kind(),
                format!("could not read {}: {error}", cache_path.display()),
            ));
        }
    };
    let Some(cached_source) = cache
        .lines()
        .find_map(|line| line.strip_prefix("CMAKE_HOME_DIRECTORY:INTERNAL="))
    else {
        return Ok(None);
    };

    let source = project.canonicalize()?;
    let cached_source = Path::new(cached_source);
    let cache_matches_source = match cached_source.canonicalize() {
        Ok(resolved) => source == resolved,
        Err(error) if error.kind() == io::ErrorKind::NotFound => false,
        Err(error) => return Err(error),
    };
    Ok((!cache_matches_source).then(|| cached_source.to_path_buf()))
}

/// Tells Cargo to rebuild the runtime when the checked-out Git commit changes.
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

/// Adds the build step to any error from the command.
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
