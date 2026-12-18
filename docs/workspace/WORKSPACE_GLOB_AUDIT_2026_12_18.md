# Cargo workspace glob audit — 2026-12-18

## Purpose

The root workspace uses the member globs `crates/core/*`, `crates/domains/*`, and `crates/bridges/*`. A top-level directory matched by one of these globs must either be a valid Cargo package with a `Cargo.toml` or be explicitly excluded. A directory containing research notes, a loose Rust source file, or an orphan integration test is not automatically a Cargo package.

This audit resolves the Ring 0 `cargo metadata` failure without weakening CI or deleting staged source.

## Inventory

The recursive Git tree was inspected at workspace-fix head `bd9610c97aa150671093e7e471f5c7824548ccac`:

| Workspace glob | Top-level directories | Missing `Cargo.toml` | Treatment |
|---|---:|---:|---|
| `crates/core/*` | 25 | 2 | Both explicitly excluded below |
| `crates/domains/*` | 163 | 6 | All six explicitly excluded below |
| `crates/bridges/*` | 20 | 0 | No exclusions needed for missing manifests |

The original core placeholder `crates/core/symthaea/examples/unused.rs` was an empty zero-byte file; deleting it removes that non-package directory from Git.

## Explicitly excluded incomplete trees

### Core

- `crates/core/symthaea-iit`: contains only `tests/pyphi_iit4_2026_intrinsic_information_parity.rs`. That test imports `symthaea_iit`, but no corresponding package/source exists in this repository revision. The test is preserved as an unowned staging artifact and is not claimed as an executed workspace test.
- `crates/core/symthaea-observation-attestation`: contains a substantial Ed25519 adapter source file, but it imports `symthaea_core::observation_fabric::{...}` types that are not defined or exported anywhere in the current repository tree. It remains staged until the shared receipt contract lands. No dummy manifest or fake core API was added.

### Domains

- `crates/domains/symthaea-architecture-engineering`: `src/lib.rs` declares numerous sibling modules that are absent from the tree; only a subset of module files is present.
- `crates/domains/symthaea-dishwasher-design`: `src/observer_evaluation.rs` imports `crate::quality` and `crate::validation`, but those module files are absent.
- `crates/domains/symthaea-experiment-design`: documentation-only directory, with no Rust source entry point.
- `crates/domains/symthaea-marine-geometry`: `src/sectional_reference.rs` imports `crate::full_envelope`, which is not present in the directory.
- `crates/domains/symthaea-rea-compat`: `src/lib.rs` declares `pub mod bundle`, but no `bundle.rs` or `bundle/mod.rs` exists.
- `crates/domains/symthaea-rea-evidence-verifier`: README-only staging directory, with no Rust source entry point.

These paths remain in Git. The exclusions are not a substitute for completing their packages; they make the incomplete state explicit and prevent unrelated workspace metadata/build checks from failing before actual packages are evaluated.

## Valid package retained

All other top-level core, domain, and bridge directories have a Cargo manifest in the audited Git tree and remain workspace members under the existing globs.

## CI / verification boundary

- Static inventory: complete for the recursive Git tree at the stated commit.
- Cargo metadata: **not yet executed on this updated branch in this authoring environment**.
- Compile, tests, Clippy and rustfmt: pending exact-head CI.
- No build pass is claimed in this document.

The CI gates are unchanged. The next Showroom Ring 0 run should demonstrate that Cargo metadata proceeds beyond workspace member discovery and into the existing package/build checks.
