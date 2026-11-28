#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "Eigen/Dense"
#include "google/protobuf/io/zero_copy_stream_impl.h"
#include "google/protobuf/util/delimited_message_util.h"
#include "mediapipe/examples/desktop/face_tracking_output.pb.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/liberated/face_geometry_estimator.h"
#include "mediapipe/tasks/cc/vision/face_geometry/libs/geometry_pipeline_metadata_loader.h"
#include "mediapipe/tasks/cc/vision/face_geometry/libs/procrustes_solver.h"
#include "mediapipe/tasks/cc/vision/face_geometry/proto/geometry_pipeline_metadata.pb.h"

namespace {

using hand_tracking_mp_lean::FaceGeometryEstimator;
using hand_tracking_mp_lean::FaceTrackingOutputData;
using hand_tracking_mp_lean::NormalizedLandmarkList;
namespace geometry = hand_tracking_mp_lean::tasks::vision::face_geometry;

constexpr int kVertices = 468;
constexpr float kVerticalFov = 63.0f;
constexpr char kMetadataPath[] =
    "mediapipe/tasks/cc/vision/face_geometry/data/"
    "geometry_pipeline_metadata_landmarks.binarypb";

struct PoseCase {
  std::string name;
  int width;
  int height;
  NormalizedLandmarkList landmarks;
};

struct FitCase {
  std::string name;
  Eigen::Matrix3Xf targets;
};

void ReadRecording(const std::string& path, int recording, int width,
                   int height, std::vector<PoseCase>& cases) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open " + path);
  google::protobuf::io::IstreamInputStream input(&file);
  for (;;) {
    FaceTrackingOutputData frame;
    bool clean_eof = false;
    if (!google::protobuf::util::ParseDelimitedFromZeroCopyStream(
            &frame, &input, &clean_eof)) {
      if (!clean_eof) throw std::runtime_error("invalid recording " + path);
      return;
    }
    for (int i = 0; i < frame.multi_face_landmarks_size(); ++i) {
      std::string name = "recording-" + std::to_string(recording) + "-" +
                         std::to_string(frame.frame_number()) + "-" +
                         std::to_string(i);
      cases.push_back({std::move(name), width, height,
                       frame.multi_face_landmarks(i)});
    }
  }
}

void AddPoseEdgeCases(std::vector<PoseCase>& cases, PoseCase seed) {
  PoseCase mirrored = seed;
  mirrored.name = "mirrored";
  for (auto& point : *mirrored.landmarks.mutable_landmark()) {
    point.set_x(1.0f - point.x());
  }
  cases.push_back(std::move(mirrored));
  cases.push_back({"portrait", seed.height, seed.width, seed.landmarks});
  cases.push_back({"invalid-frame", seed.width, 0, seed.landmarks});

  float mean_x = 0.0f;
  float mean_y = 0.0f;
  for (int i = 0; i < kVertices; ++i) {
    mean_x += (seed.landmarks.landmark(i).x() - mean_x) / (i + 1);
    mean_y += (seed.landmarks.landmark(i).y() - mean_y) / (i + 1);
  }
  float radius = 0.0f;
  for (int i = 0; i < kVertices; ++i) {
    const auto& point = seed.landmarks.landmark(i);
    radius = std::max(radius, std::hypot(point.x() - mean_x, point.y() - mean_y));
  }
  const std::array<std::pair<const char*, float>, 3> compact_cases = {{
      {"compact", 0.0f}, {"below-cutoff", 0.00095f}, {"above-cutoff", 0.00105f},
  }};
  for (const auto& [name, target_radius] : compact_cases) {
    PoseCase sample = seed;
    sample.name = name;
    const float scale = target_radius / radius;
    for (auto& point : *sample.landmarks.mutable_landmark()) {
      point.set_x(0.5f + (point.x() - mean_x) * scale);
      point.set_y(0.5f + (point.y() - mean_y) * scale);
      point.set_z(point.z() * scale);
    }
    cases.push_back(std::move(sample));
  }
}

void WriteMatrix(std::ostream& out, const float* values) {
  for (int i = 0; i < 16; ++i) out << ' ' << values[i];
}

template <class Operation>
void Benchmark(const char* name, std::size_t case_count, Operation operation) {
  constexpr std::size_t kCalls = 3000;
  double sum = 0.0;
  for (std::size_t i = 0; i < 1000; ++i) sum += operation(i % case_count);
  std::array<double, 7> times;
  for (double& time : times) {
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kCalls; ++i) sum += operation(i % case_count);
    time = std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now() - start).count() /
           kCalls;
  }
  std::sort(times.begin(), times.end());
  std::cout << name << " median " << times[3] << " us/call (batch range "
            << times.front() << ".." << times.back() << ", checksum " << sum
            << ")\n";
}

void Run(int argc, char** argv) {
  if (argc < 6) {
    throw std::runtime_error(
        "usage: face_geometry_parity_reference "
        "<asset-root> <corpus.txt> <width> <height> <recording.pb>...");
  }
  const std::string assets = argv[1];
  const int width = std::stoi(argv[3]);
  const int height = std::stoi(argv[4]);
  if (width <= 0 || height <= 0) {
    throw std::runtime_error("recording dimensions must be positive");
  }
  std::vector<PoseCase> cases;
  for (int i = 5; i < argc; ++i) {
    ReadRecording(argv[i], i - 5, width, height, cases);
  }
  if (cases.empty()) throw std::runtime_error("recordings contain no faces");
  for (const auto& sample : cases) {
    const int count = sample.landmarks.landmark_size();
    if (count != kVertices && count != 478) {
      throw std::runtime_error(sample.name + " has an unexpected landmark count");
    }
  }
  const std::size_t recorded_count = cases.size();

  auto estimator = FaceGeometryEstimator::Create(kVerticalFov, &assets);
  if (!estimator.ok()) throw std::runtime_error(estimator.status().ToString());
  auto estimate = [&](const PoseCase& sample) {
    return (*estimator)->Estimate(sample.landmarks, sample.width, sample.height);
  };
  std::vector<std::size_t> benchmark_cases;
  for (std::size_t i = 0; i < recorded_count; ++i) {
    const auto result = estimate(cases[i]);
    if (!result.ok()) {
      throw std::runtime_error(cases[i].name + ": " + result.status().ToString());
    }
    if (result->has_value()) benchmark_cases.push_back(i);
  }
  if (benchmark_cases.empty()) {
    throw std::runtime_error("recordings contain no estimable face poses");
  }
  AddPoseEdgeCases(cases, cases[benchmark_cases.front()]);

  auto metadata =
      geometry::ReadGeometryPipelineMetadata(assets + "/" + kMetadataPath);
  if (!metadata.ok()) throw std::runtime_error(metadata.status().ToString());

  const auto& vertices = metadata->canonical_mesh().vertex_buffer();
  if (vertices.size() != 5 * kVertices) {
    throw std::runtime_error("expected a 468-vertex canonical face");
  }
  Eigen::Matrix3Xf source(3, kVertices);
  for (int i = 0; i < source.cols(); ++i) {
    source.col(i) << vertices.Get(5 * i), vertices.Get(5 * i + 1),
        vertices.Get(5 * i + 2);
  }
  Eigen::VectorXf weights = Eigen::VectorXf::Zero(source.cols());
  for (const auto& weight : metadata->procrustes_landmark_basis()) {
    weights(weight.landmark_id()) = weight.weight();
  }
  const Eigen::Matrix3f rotation =
      Eigen::AngleAxisf(0.23f, Eigen::Vector3f(1, 2, 3).normalized())
          .toRotationMatrix();
  const Eigen::Matrix3Xf targets =
      (1.2f * rotation * source).colwise() + Eigen::Vector3f(0.7f, -1.3f, -58.0f);
  std::vector<FitCase> fit_cases = {
      {"known-transform", targets},
      {"reflected-target", targets},
      {"planar-target", targets},
      {"zero-target", Eigen::Matrix3Xf::Zero(3, kVertices)},
  };
  fit_cases[1].targets.row(0) *= -1.0f;
  fit_cases[2].targets.row(2).setZero();
  const auto solver = geometry::CreateFloatPrecisionProcrustesSolver();

  std::ofstream out(argv[2]);
  if (!out) throw std::runtime_error("cannot write corpus");
  out << "face-geometry-parity 1\n"
      << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (const auto& sample : cases) {
    const auto result = estimate(sample);
    out << "pose " << sample.name << ' ' << sample.width << ' ' << sample.height
        << ' ' << kVerticalFov;
    if (!result.ok()) {
      out << " error";
    } else if (!result->has_value()) {
      out << " none";
    } else {
      out << " ok";
      WriteMatrix(out, (**result).canonical_to_runtime_column_major.data());
    }
    out << ' ' << sample.landmarks.landmark_size();
    for (const auto& point : sample.landmarks.landmark()) {
      out << ' ' << point.x() << ' ' << point.y() << ' ' << point.z();
    }
    out << '\n';
  }
  for (const auto& sample : fit_cases) {
    Eigen::Matrix4f transform;
    out << "fit " << sample.name << " 0 0 0";
    if (solver->SolveWeightedOrthogonalProblem(source, sample.targets, weights,
                                               transform).ok()) {
      out << " ok";
      WriteMatrix(out, transform.data());
    } else {
      out << " error";
    }
    out << ' ' << sample.targets.cols();
    for (int i = 0; i < sample.targets.cols(); ++i) {
      out << ' ' << sample.targets(0, i) << ' ' << sample.targets(1, i) << ' '
          << sample.targets(2, i);
    }
    out << '\n';
  }
  out.close();
  if (!out) throw std::runtime_error("could not finish writing corpus");

  std::cout << "Wrote " << recorded_count << " recorded faces ("
            << benchmark_cases.size() << " with pose), "
            << cases.size() - recorded_count << " pose edge cases, and "
            << fit_cases.size() << " weighted fits\n";
  Benchmark("C++ recorded face pose", benchmark_cases.size(), [&](std::size_t i) {
    return estimate(cases[benchmark_cases[i]])
        .value()
        .value()
        .canonical_to_runtime_column_major[14];
  });
  Benchmark("C++ single weighted fit", fit_cases.size() - 1, [&](std::size_t i) {
    Eigen::Matrix4f transform;
    if (!solver->SolveWeightedOrthogonalProblem(source, fit_cases[i].targets,
                                                weights, transform).ok()) {
      throw std::runtime_error("weighted fit benchmark failed");
    }
    return transform(2, 3);
  });
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
