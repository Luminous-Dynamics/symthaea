# Exact factor-graph validation workspace

This isolated Cargo manifest points directly at the production
symthaea-factor-graph source and registers both production examples as Cargo
targets. It allows the original crate tests and examples to be compiled without
resolving unrelated members of the repository root workspace.

The package name is kept identical to the production crate so examples can use
the real `symthaea_factor_graph` public API.

Run:

    cargo test --manifest-path tools/rust-exact-validation/Cargo.toml --all-targets
    cargo run --manifest-path tools/rust-exact-validation/Cargo.toml --example population_economy_transition
    rustfmt --check crates/domains/symthaea-factor-graph/src/exact.rs crates/domains/symthaea-factor-graph/examples/economic_macro_scenario.rs crates/domains/symthaea-factor-graph/examples/population_economy_transition.rs
