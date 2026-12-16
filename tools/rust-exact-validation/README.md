# Exact factor-graph validation workspace

This is an isolated Cargo workspace that imports the production
symthaea-factor-graph source file by path and re-exports the real factor graph,
BP configuration and exact inference module. cargo test therefore compiles
and runs the real crate's existing unit tests, including the exact-inference
tests, without resolving unrelated members of the repository root workspace.

It is a validation harness, not a second production crate.

Run:

    cargo fmt --manifest-path tools/rust-exact-validation/Cargo.toml --all -- --check
    cargo test --manifest-path tools/rust-exact-validation/Cargo.toml --all-targets
