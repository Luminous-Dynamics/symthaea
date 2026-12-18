# Reachability-derived source manifests

**Status:** finite-kernel research verifier, 2026-12-18. Script: `scripts/verify_reachable_source_manifest.py`.

A correct hash of a supplied source-state list is not proof that the list contains every state reachable by a controller. This verifier derives the reachable support from a finite transition-kernel artifact.

## Contract

The input contains every declared state, initial states, and a normalized outgoing transition row for every state. Probabilities are parsed as exact rationals. The verifier checks that successor states are inside the declared state universe, rows have unique destinations, all rows are exactly normalized, and all kernel states have a row.

It then performs BFS from the initial-state set using only transitions with strictly positive probability. Zero-probability support entries are retained in the model digest but do not make a state reachable. The derived sorted reachable-state list is hashed using the same `rtl-source-scope-v1` convention consumed by the exact-TV receipt verifier. The full kernel is also content-addressed from schema, state set, initial set and canonical rational transition rows.

An optional declared source list must equal the derived reachable set, or may be a conservative superset when `--allow-conservative-superset` is selected. In superset mode, all included states must still belong to the model's state universe. Every row in that superset must then be covered by the downstream TV receipt.

## Local fixture

Four states are reachable from `s0`; an isolated state remains excluded even though a zero-probability edge points to it. The conservative-superset mode correctly permits including that unreachable-but-declared state. Ten invalid fixtures reject incomplete rows, duplicate states/rows, unknown successors, negative or non-normalized probabilities, stale digests and missing initial states.

Run `python3 scripts/verify_reachable_source_manifest.py`.

## Assurance boundary

This derives graph reachability from the supplied kernel bytes; it does not prove those bytes are the deployed model. The expected kernel/file digests must be anchored by trusted build provenance. Initial-state coverage must also be complete; an omitted deployment initial state can make the derived reachable set unsound. For partially observed, unbounded or learned support models, a finite exact-state graph may be unavailable; use a conservative support abstraction with its own verified contract.

This verifier does not replace signature verification, model attestation or runtime monitoring. It closes one narrower hole: the downstream row-T V receipt can consume a source scope derived by traversing a declared finite kernel rather than trusting a user-supplied list.

## Generated property testing

The companion `scripts/verify_reachability_properties.py` generates 5,000 seeded finite kernels and compares the verifier's BFS result with an independent fixed-point reachability oracle. It includes random cycles, multiple initial states and zero-probability support entries. This is a property test of the finite graph implementation, not a deployment-model attestation.

## Unified receipt path

The `ASSURANCE_BUNDLE.md` note documents how the derived source-scope digest is passed to exact-TV and statistical receipt checks. The bundle verifier requires their operator-pair identifiers to agree and validates one outer digest over the complete evidence package.

## Rust artifact bridge

The Rust crate now provides `artifact_export::export_kernel_json` and an `export_kernel` example. The exporter emits each transition as a shortest-roundtrip decimal string bound to its original binary64 bit pattern. `scripts/build_manifest_from_rust_kernel_export.py` checks the bit binding, converts decimals to exact rational masses, exactly normalizes each row, and invokes the reachability verifier to produce a source-scope manifest and bundle fragment.

Any row renormalization is reported as a separate half-L1 correction diagnostic, never silently treated as a TV certificate. CI runs the exporter and converter from an actual Rust example artifact. See [RECEIPT_EXPORT.md](RECEIPT_EXPORT.md) for the data contract and limitations.
