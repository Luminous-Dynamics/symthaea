# Exact factor-graph validation workspace

This is an isolated Cargo workspace that imports the production
symthaea-factor-graph source file by path and re-exports the real factor graph,
BP configuration and exact inference module. cargo test therefore compiles
and runs the real crate's existing unit tests, including the exact-inference
tests, without resolving unrelated members of the repository root workspace.

It is a validation harness, not a second production crate.

Run:

    rustfmt --check crates/domains/symthaea-factor-graph/src/exact.rs crates/domains/symthaea-factor-graph/examples/economic_macro_scenario.rs tools/rust-exact-validation/src/lib.rs
    cargo test --manifest-path tools/rust-exact-validation/Cargo.toml --all-targets
