# MEL-HEAR-019 reference envelope validator v0.1

Standalone Rust validator for set-valued musical annotation references.

Qualification commands (Rust 1.96.0):

    cargo fmt --all -- --check
    cargo test --locked --all-targets
    cargo clippy --locked --all-targets -- -D warnings
    cargo run --locked -- ../../benchmarks/mel/fixtures/mel-hear-019-reference-envelope-synthetic-v0-1.json

The fixture is synthetic metadata only. It demonstrates unanimous semantic interpretation with boundary variation, ambiguous source attribution, a not-estimable target and a missing target. It does not contain audio or establish human-annotation reliability.

The validator binds case, source, protocol, annotation and envelope identities; rejects model/peer/ground-truth exposure; checks support intervals and confidence; preserves per-annotator dispositions; verifies admissible interpretation sets; and requires qualified adjudication lineage for ambiguous-to-resolved transitions.

Raw annotator agreement fractions are not reported as probabilities of physical truth. Exact synthetic truth, physical evidence and human-reference envelopes remain separate evidence classes.
