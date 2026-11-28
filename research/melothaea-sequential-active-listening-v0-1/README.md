# MEL-HEAR-018 sequential active listening planner v0.1

Standalone finite-horizon planner for bounded discrete measurement problems.

Qualification commands (Rust 1.96.0):

    cargo fmt --all -- --check
    cargo test --locked --all-targets
    cargo clippy --locked --all-targets -- -D warnings
    cargo run --locked -- ../../benchmarks/mel/fixtures/mel-hear-018-xor-complementary-probes-v0-1.json

The XOR fixture is a synthetic known-answer counterexample to myopic one-step EVSI. One-step policy stops at risk 0.5; the two-step planner should select both complementary probes and reach expected risk zero at total cost two. This does not establish real-audio performance.

The planner returns a conditional policy tree. Branches represent hypothetical outcomes only; the planner does not claim an outcome has been observed. A runtime adapter must bind an actual observed result to the exact action/source/result receipts before updating a live belief and replanning.

V0.1 uses one scalar hard budget, unique action use and at most four lookahead steps. Multiple independent resource dimensions and calibrated auditory likelihoods are future work.
