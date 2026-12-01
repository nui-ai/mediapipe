use std::error::Error;
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::str::{FromStr, SplitWhitespace};
use std::time::Instant;

use nalgebra::{Matrix4, Vector3};
use nui_mediapipe::geometry::FaceGeometry;
use serde::Serialize;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Pose,
    Fit,
}

struct Case {
    kind: Kind,
    name: String,
    width: i32,
    height: i32,
    vertical_fov: f32,
    expected: Outcome,
    points: Vec<Vector3<f32>>,
}

enum Outcome {
    Pose(Matrix4<f32>),
    NoPose,
    Error,
}

impl Outcome {
    fn label(&self) -> &'static str {
        match self {
            Self::Pose(_) => "ok",
            Self::NoPose => "none",
            Self::Error => "error",
        }
    }

    fn report(&self) -> PoseOutput<'_> {
        PoseOutput {
            status: self.label(),
            matrix_column_major: match self {
                Self::Pose(matrix) => Some(matrix.as_slice()),
                Self::NoPose | Self::Error => None,
            },
        }
    }
}

#[derive(Serialize)]
struct PoseOutput<'a> {
    status: &'a str,
    matrix_column_major: Option<&'a [f32]>,
}

#[derive(Serialize)]
struct CaseReport<'a> {
    case: &'a str,
    kind: &'a Kind,
    reference: PoseOutput<'a>,
    candidate: PoseOutput<'a>,
    metrics: Option<ErrorMetrics>,
    failure: Option<&'a str>,
}

impl Case {
    fn is_recorded(&self) -> bool {
        self.kind == Kind::Pose && self.name.starts_with("recording-")
    }

    fn has_reference_pose(&self) -> bool {
        matches!(self.expected, Outcome::Pose(_))
    }

    fn run(
        &self,
        geometry: &FaceGeometry,
    ) -> std::result::Result<Option<Matrix4<f32>>, &'static str> {
        match self.kind {
            Kind::Pose => {
                geometry.estimate(&self.points, self.width, self.height, self.vertical_fov)
            }
            Kind::Fit => geometry.fit(&self.points).map(Some),
        }
    }
}

fn next<'a>(tokens: &mut SplitWhitespace<'a>) -> Result<&'a str> {
    tokens
        .next()
        .ok_or_else(|| "incomplete reference case".into())
}

fn parse<T: FromStr>(tokens: &mut SplitWhitespace<'_>) -> Result<T>
where
    T::Err: Error + 'static,
{
    Ok(next(tokens)?.parse()?)
}

fn read_case(line: &str) -> Result<Case> {
    let mut tokens = line.split_whitespace();
    let kind = match next(&mut tokens)? {
        "pose" => Kind::Pose,
        "fit" => Kind::Fit,
        unknown => return Err(format!("unknown case kind {unknown}").into()),
    };
    let name = next(&mut tokens)?.to_owned();
    let width = parse(&mut tokens)?;
    let height = parse(&mut tokens)?;
    let vertical_fov = parse(&mut tokens)?;
    let expected = match next(&mut tokens)? {
        "ok" => {
            let mut values = [0.0; 16];
            for value in &mut values {
                *value = parse(&mut tokens)?;
            }
            Outcome::Pose(Matrix4::from_column_slice(&values))
        }
        "none" => Outcome::NoPose,
        "error" => Outcome::Error,
        unknown => return Err(format!("unknown C++ result {unknown}").into()),
    };
    let count: usize = parse(&mut tokens)?;
    let mut points = Vec::with_capacity(count);
    for _ in 0..count {
        points.push(Vector3::new(
            parse(&mut tokens)?,
            parse(&mut tokens)?,
            parse(&mut tokens)?,
        ));
    }
    if tokens.next().is_some() {
        return Err("unexpected fields after reference points".into());
    }

    Ok(Case {
        kind,
        name,
        width,
        height,
        vertical_fov,
        expected,
        points,
    })
}

fn read_corpus(path: &Path) -> Result<Vec<Case>> {
    let mut lines = BufReader::new(File::open(path)?).lines();
    if lines.next().transpose()?.as_deref() != Some("face-geometry-parity 1") {
        return Err("unsupported face geometry corpus format".into());
    }
    lines
        .enumerate()
        .map(|(i, line)| {
            read_case(&line?).map_err(|error| format!("corpus line {}: {error}", i + 2).into())
        })
        .collect()
}

#[derive(Default, Serialize)]
struct ErrorMetrics {
    rotation_degrees: f64,
    relative_scale: f64,
    translation_cm: f64,
    matrix_entry: f64,
}

impl ErrorMetrics {
    fn between(
        actual: &Matrix4<f32>,
        expected: &Matrix4<f32>,
    ) -> std::result::Result<Self, &'static str> {
        if !(actual.iter().chain(expected.iter()).all(|x| x.is_finite())) {
            return Err("non-finite pose matrix");
        }
        let actual = actual.cast::<f64>();
        let expected = expected.cast::<f64>();
        let actual_basis = actual.fixed_view::<3, 3>(0, 0);
        let expected_basis = expected.fixed_view::<3, 3>(0, 0);
        let actual_scale = actual_basis.column(0).norm();
        let expected_scale = expected_basis.column(0).norm();
        if actual_scale <= 0.0 || expected_scale <= 0.0 || actual_basis.determinant() <= 0.0 {
            return Err("degenerate or reflected pose matrix");
        }

        let rotation_delta = actual_basis / actual_scale - expected_basis / expected_scale;
        // Frobenius distance gives the angle without acos cancellation around zero.
        let half_angle_sin = (rotation_delta.norm() / (2.0 * 2.0_f64.sqrt())).min(1.0);
        Ok(Self {
            rotation_degrees: (2.0 * half_angle_sin.asin()).to_degrees(),
            relative_scale: ((actual_scale - expected_scale) / expected_scale).abs(),
            translation_cm: (actual.fixed_view::<3, 1>(0, 3) - expected.fixed_view::<3, 1>(0, 3))
                .norm(),
            matrix_entry: (actual - expected).abs().max(),
        })
    }

    fn accumulate(&mut self, sample: &Self) {
        self.rotation_degrees = self.rotation_degrees.max(sample.rotation_degrees);
        self.relative_scale = self.relative_scale.max(sample.relative_scale);
        self.translation_cm = self.translation_cm.max(sample.translation_cm);
        self.matrix_entry = self.matrix_entry.max(sample.matrix_entry);
    }
}

impl std::fmt::Display for ErrorMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "rotation {:.3e} deg, relative scale {:.3e}, translation {:.3e} cm, matrix entry {:.3e}",
            self.rotation_degrees, self.relative_scale, self.translation_cm, self.matrix_entry,
        )
    }
}

fn compare(
    cases: &[Case],
    geometry: &FaceGeometry,
    mut report: Option<BufWriter<File>>,
) -> Result<usize> {
    const MAX_ROTATION_DEGREES: f64 = 0.01;
    const MAX_RELATIVE_SCALE: f64 = 1e-4;
    const MAX_TRANSLATION_CM: f64 = 0.005;
    const MAX_RELATIVE_TRANSLATION: f64 = 1e-5;

    let mut recorded = ErrorMetrics::default();
    let mut recorded_count = 0;
    let mut absent_recorded = 0;
    let mut failures = 0;
    for case in cases {
        let result = case.run(geometry);
        let actual = match result {
            Ok(Some(matrix)) => Outcome::Pose(matrix),
            Ok(None) => Outcome::NoPose,
            Err(_) => Outcome::Error,
        };
        let mut failure = None;
        let mut errors = None;
        if actual.label() != case.expected.label() {
            eprintln!(
                "{}: C++ {}, Rust {} {result:?}",
                case.name,
                case.expected.label(),
                actual.label(),
            );
            failure = Some("different pose outcomes");
        } else if let (Outcome::Pose(actual), Outcome::Pose(expected)) = (&actual, &case.expected) {
            match ErrorMetrics::between(actual, expected) {
                Err(error) => {
                    eprintln!("{}: {error}", case.name);
                    failure = Some(error);
                }
                Ok(metrics) if case.kind == Kind::Pose && case.name == "above-cutoff" => {
                    // This synthetic cloud spans only a few pixels. Check pose
                    // validity and report the differences at that inferred depth.
                    println!("{}: {metrics} (diagnostic)", case.name);
                    errors = Some(metrics);
                }
                Ok(metrics) => {
                    let reference_distance = expected.cast::<f64>().fixed_view::<3, 1>(0, 3).norm();
                    if metrics.rotation_degrees > MAX_ROTATION_DEGREES
                        || metrics.relative_scale > MAX_RELATIVE_SCALE
                        || metrics.translation_cm
                            > MAX_TRANSLATION_CM + MAX_RELATIVE_TRANSLATION * reference_distance
                    {
                        eprintln!("{}: parity tolerance exceeded ({metrics})", case.name);
                        eprintln!(
                            "  C++ translation {:?}, Rust translation {:?}",
                            expected.fixed_view::<3, 1>(0, 3).into_owned().as_slice(),
                            actual.fixed_view::<3, 1>(0, 3).into_owned().as_slice(),
                        );
                        failure = Some("parity tolerance exceeded");
                    }
                    if case.is_recorded() {
                        recorded.accumulate(&metrics);
                        recorded_count += 1;
                    } else {
                        println!("{}: {metrics}", case.name);
                    }
                    errors = Some(metrics);
                }
            }
        } else if case.is_recorded() {
            absent_recorded += 1;
        } else {
            println!("{}: both {}", case.name, actual.label());
        }
        failures += usize::from(failure.is_some());
        if let Some(writer) = &mut report {
            serde_json::to_writer(
                &mut *writer,
                &CaseReport {
                    case: &case.name,
                    kind: &case.kind,
                    reference: case.expected.report(),
                    candidate: actual.report(),
                    metrics: errors,
                    failure,
                },
            )?;
            writer.write_all(b"\n")?;
        }
    }
    if let Some(writer) = &mut report {
        writer.flush()?;
    }
    println!(
        "{recorded_count} recorded poses, {absent_recorded} recorded faces without pose. Maximum errors: {recorded}",
    );
    Ok(failures)
}

fn benchmark(name: &str, cases: &[&Case], geometry: &FaceGeometry) {
    const CALLS: usize = 3000;
    let run = |i: usize| {
        let pose = black_box(cases[i % cases.len()])
            .run(black_box(geometry))
            .expect("benchmark case was checked for parity")
            .expect("benchmark case must yield a pose");
        f64::from(black_box(pose[(2, 3)]))
    };
    let mut sum: f64 = (0..1000).map(run).sum();
    let mut times = [0.0_f64; 7];
    for time in &mut times {
        let start = Instant::now();
        for i in 0..CALLS {
            sum += run(i);
        }
        *time = start.elapsed().as_secs_f64() * 1e6 / CALLS as f64;
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{name} median {:.3} us/call (batch range {:.3}..{:.3}, checksum {:.3})",
        times[3], times[0], times[6], sum,
    );
}

fn main() -> Result<()> {
    let arguments: Vec<_> = std::env::args_os().collect();
    let (metadata, corpus, report_path) = match arguments.as_slice() {
        [_, metadata, corpus] => (metadata, corpus, None),
        [_, metadata, corpus, flag, path] if flag == "--report" => (metadata, corpus, Some(path)),
        _ => {
            return Err("usage: face_geometry_parity <metadata.binarypb> <corpus.txt> [--report <poses.jsonl>]".into());
        }
    };
    let geometry = FaceGeometry::from_metadata(&fs::read(metadata)?)?;
    let cases = read_corpus(Path::new(corpus))?;
    let recorded: Vec<_> = cases
        .iter()
        .filter(|case| case.is_recorded() && case.has_reference_pose())
        .collect();
    let fits: Vec<_> = cases
        .iter()
        .filter(|case| case.kind == Kind::Fit && case.has_reference_pose())
        .collect();
    if recorded.is_empty() || fits.is_empty() {
        return Err("expected recorded poses and weighted fits in the corpus".into());
    }
    let report = report_path
        .map(File::create_new)
        .transpose()?
        .map(BufWriter::new);
    let failures = compare(&cases, &geometry, report)?;
    if recorded
        .iter()
        .chain(&fits)
        .all(|case| matches!(case.run(&geometry), Ok(Some(_))))
    {
        benchmark("Rust recorded face pose", &recorded, &geometry);
        benchmark("Rust single weighted fit", &fits, &geometry);
    }
    if failures > 0 {
        return Err(format!("{failures} cases exceeded parity criteria").into());
    }
    Ok(())
}
