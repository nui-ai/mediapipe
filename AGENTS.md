# Agent Guidelines

Read and follow [Core's `AGENTS.md`](https://github.com/nui-ai/core/blob/main/AGENTS.md)
for this repository. The Cargo commands below replace Core's Cargo alias
guidance for verification.

## Verification

- For Rust changes, run `cargo test --locked`.
- For changes that affect inference or the TensorFlow Lite build, also run
  `cargo test --locked --release --features bundled-runtime`. See the
  [TensorFlow Lite build prerequisites](tflite-runtime/README.md#building-and-testing).
