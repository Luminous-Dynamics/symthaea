# First-return profile implementation: local verification report

Date: 2026-12-17

## Exact fixture

Command:

    python3 crates/domains/symthaea-markov/validation/verify_first_return_profile.py

Result: PASS.

- Exact arithmetic: Python fractions.
- Observer states: 2.
- Hidden states: 1.
- Horizon: 3.
- Return-probability cells checked: 12.
- Maximum exact mass-conservation residual: 0.

## Seeded metamorphic suite

Command:

    python3 crates/domains/symthaea-markov/validation/verify_first_return_properties.py

Result: PASS.

- Seed: 20261217.
- Generated exact-rational DTMCs: 400.
- State counts: 2 through 6.
- First-return matrix cells checked: 16,425.
- Properties: exact finite-prefix mass conservation, observer-order permutation invariance, and state-relabeling invariance.

## Rust qualification

Not yet run in the authoring environment. The environment did not contain rustc, cargo, or rustfmt. Run the repository's pinned Nix development shell and follow CONTRIBUTING.md:

    nix develop
    cargo fmt --all -- --check
    cargo test -p symthaea-markov
    cargo clippy -p symthaea-markov --all-targets -- -D warnings

The pull request's GitHub Actions checks are authoritative for integration qualification. A missing or skipped check is not a pass.

## Semantic limits

The output named unresolved mass means probability still outside the observer at the finite horizon. It includes both paths that may return later and paths that never return. It is not an infinite-horizon escape probability.

The implementation is dense and finite-horizon. It does not claim to implement the full recursive policy/meta-policy semantics, and it is not a replacement for PRISM or Storm.
