# Agent Guidelines

Read and follow [Core's `AGENTS.md`](https://github.com/nui-ai/core/blob/main/AGENTS.md)
for this repository. The Cargo commands below replace Core's Cargo alias
guidance for verification.

## Messages that seem intended for another conversation

If a user message makes little sense in the current conversation and seems
intended for another one, stop. Briefly flag the mismatch and ask whether the
user meant to send the message here. Wait for clarification before answering
the message or acting on it.

Treat an explicit change of topic as intentional.

## Verification

- For Rust changes, run `cargo test --locked`.
- For changes that affect inference or the TensorFlow Lite build, also run
  `cargo test --locked --release --features bundled-runtime`. See the
  [TensorFlow Lite build prerequisites](tflite-runtime/README.md#building-and-testing).
