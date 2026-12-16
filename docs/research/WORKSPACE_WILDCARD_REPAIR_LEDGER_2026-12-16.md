# Wildcard workspace repair ledger — 2026-12-16

**Scope:** `crates/core/*`, `crates/domains/*`, and `crates/bridges/*` workspace members; orphan-module checks; missing source/module ownership.
**Policy:** No manifest is fabricated for incomplete code. Existing work is preserved, and code is included in the workspace only when its source and dependency surface are sufficiently complete to test.

## Structural repair

A recursive Git tree audit now reports:

| Workspace family | Direct child directories | Missing `Cargo.toml` |
|---|---:|---:|
| `crates/core/*` | 24 | 0 |
| `crates/domains/*` | 158 | 0 |
| `crates/bridges/*` | 20 | 0 |

### Restored real packages

- `symthaea-observation-attestation`: restored the missing manifest around its 60 KB detached Ed25519 observation-attestation implementation. Dependencies match imports: `ed25519-dalek`, `serde`, `blake3`, `thiserror`, and the local `symthaea-core`.
- `symthaea-rea-compat`: restored a package manifest around the strict REA Evidence envelope implementation and named its library `rea_compat` for existing consumer compatibility. Removed an export of `bundle` because neither `src/bundle.rs` nor `src/bundle/mod.rs` exists and no in-repository caller imports it. Its absence is documented in `REA_EVIDENCE_BUNDLE_EXTENSION_NOT_IMPLEMENTED.md`.

## Restored module wiring

- FEP crate root now declares `hierarchical_information_gain`.
- Engineering crate root now declares `provenance_graph`.
- Muse crate root declares `symbolic_import` and `teaching_corpus` only with the `studio` feature; the Studio binary calls both.

These source modules are now reachable from their owning crate roots. Their tests still require the owning package CI to compile and pass.

## Preserved, incomplete artifacts

The following directories were not made into pretend crates. Their source/documents were moved to `docs/research` or `docs/research/quarantine`, preserving the original source bytes and recording the original path.

| Original directory | Preserved artifact | Reason it is not currently executable |
|---|---|---|
| `symthaea-architecture-engineering` | Root and two Rust modules under `orphan-domain-prototypes` | Root declares many module files not present; temporal module also depends on absent `temporal_intervention_family`. |
| `symthaea-dishwasher-design` | Observer source in quarantine; benchmark proposal in `docs/research/DISHWASHER_ADAPTIVE_OBSERVER_BENCHMARK_V0_1.md` | Source imports missing `quality` and `validation` modules; no complete crate contract. |
| `symthaea-marine-geometry` | Sectional reference source in quarantine | Imports absent `full_envelope` source/types; no complete crate. |
| `symthaea-experiment-design` | Covariance v0.2 proposal in quarantine | Document explicitly says the refactor is unmerged, lacks its referenced local fixture/schema and is not CI-qualified. |
| `symthaea-rea-evidence-verifier` | README and workflow preserved in quarantine | Directory had no Cargo manifest, implementation, or tests; workflow invoked commands for a nonexistent package. |
| `symthaea-iit` | PyPhi Eq. 13 parity test preserved in quarantine | Original test references an API with no implementation or crate manifest in history. It is not a passing test. |
| Empty `symthaea` placeholder | Removed | Only a zero-byte `examples/unused.rs` file existed. |

The stale `rea-evidence-receipt.yml` workflow was removed because it ran `cargo fmt/test -p symthaea-rea-evidence-verifier` against a package that did not exist. Its exact contents remain archived under quarantine.

## Validation state

The recursive tree audit verifies only that every direct child of the three workspace wildcard families has a manifest. It does not establish that Cargo metadata, dependency resolution, package compilation, tests, formatting, Clippy or full CI pass.

Required exact-head gates remain:

1. `cargo metadata --no-deps --format-version 1` / Showroom Ring 0.
2. Workspace target integrity and orphan-module check.
3. `cargo test -p symthaea-observation-attestation`.
4. `cargo test -p symthaea-rea-compat`.
5. `cargo test -p symthaea-fep` (including the restored module).
6. `cargo test -p symthaea-engineering` (including provenance graph).
7. `cargo test -p symthaea-muse --features studio --bin muse_studio` and applicable library tests.
8. Full CI, formatting and strict Clippy.

No pass is inferred from a queued, skipped, or partially executed check.
