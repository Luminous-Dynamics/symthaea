# PEI-042 standalone Rust harness

This nested Cargo workspace imports the production source file:

    crates/bridges/symthaea-ple-bridge/src/lib.rs

It intentionally does not participate in the root workspace. It allows the
protocol bridge's actual Rust unit tests to run while unrelated root workspace
manifest defects are being repaired.

Run:

    cargo test --manifest-path tools/pei-042-standalone-harness/Cargo.toml
    cargo clippy --manifest-path tools/pei-042-standalone-harness/Cargo.toml --all-targets -- -D warnings

This validates the production protocol bridge source and tests. It does not
implement a WebSocket server, model caller, task runtime, artifact exporter,
or official PLE score run.
