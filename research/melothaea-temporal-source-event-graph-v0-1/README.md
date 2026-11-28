# MEL-HEAR-017 temporal source/event graph evaluator v0.1

Standalone Rust evaluator for evidence-bound temporal source/event graphs.

Qualification commands (Rust 1.96.0):

    cargo fmt --all -- --check
    cargo test --locked --all-targets
    cargo clippy --locked --all-targets -- -D warnings
    cargo run --locked -- ../../benchmarks/mel/fixtures/mel-hear-017-overlapping-chord-v0-1.json

The committed fixture is synthetic. It checks contract and evaluator behavior only; it does not contain audio, run a perception model, or establish real-world grouping capability.

V0.1 matches component and event nodes by sample-time support IoU (threshold 0.5) using maximum-weight bipartite assignment. Only mutual unique-best correspondences are accepted; ambiguous candidates are counted and left unmatched. Frequency support is validated against Nyquist but is not part of the matching score. Source nodes are matched from mapped component membership. Relation scoring uses typed endpoints and source/component/event witnesses. Reference records are evaluator-only and must never be sent to the model.

The report separates component discovery, event discovery, source association, ambiguous match candidates, all relation edges, event composition, event continuation and identifiability. It also rejects sample-clock values above the JavaScript-safe JSON integer bound. Stem reconstruction scores are deliberately outside this evaluator.

Eleven authored tests cover exact known-answer behavior, provenance substitution, typed relation endpoints, hyperedge witnesses, sample-clock bounds, non-identifiability, prediction-node renaming, ambiguous support ties, non-finite confidence and unknown JSON fields. The exact-head workflow remains the qualification authority.
