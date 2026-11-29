# MEL-HEAR-023 compositional claim bundles v0.1

Standalone Rust evaluator for composing multiple MEL-HEAR-022 scalar property-effect reports into a typed, non-compensatory musical claim.

## Qualification commands (Rust 1.96.0)

    cargo fmt --all -- --check
    cargo test --locked --all-targets
    cargo clippy --locked --all-targets -- -D warnings
    cargo run --locked -- ../../benchmarks/mel/fixtures/mel-hear-023-remix-contract-v0-1.json

The CLI fixture contains three required obligations (preserve chord quality, preserve groove ratio, change lead timbre) and one optional monitor (loudness envelope). Every required scalar report is individually Supported; the monitor is Ambiguous but does not gate the bundle. The expected logical disposition is Supported, with confirmation status ExploratoryOnly because there is no family-adjustment receipt.

The scalar report hashes are computed over their assessment payloads using the MEL-HEAR-022 v0.1 canonical serde representation. The bundle evaluator recomputes each scalar report digest before composition.

## Typed obligations

- Preserve: required scalar effect must be invariant.
- Change: required scalar effect must be non-invariant or equivariant.
- Allowed: optional; changes are permitted but cannot earn required success credit.
- Monitor: optional; report but do not gate.

Required properties use strict all-of composition. One Contradicted required property makes the bundle Contradicted. Otherwise any Ambiguous/NotEstimable/Invalid required property makes the bundle Indeterminate. Any required Invalid member makes the bundle Invalid; otherwise any required Contradicted member makes it Contradicted; otherwise any required Ambiguous or NotEstimable member makes it Indeterminate. Invalid, contradicted and indeterminate required-member counts are reported separately. Only all-Supported required members yield logical Supported. Weighted means, majority votes and average confidence cannot compensate for a failed obligation.

V0.1 allows one unique member per property ID per bundle and one source/output artifact pair.

## Exploratory and confirmatory status

A logical conjunction is not automatically a family-wise confirmatory result. A confirmatory bundle must provide a pre-registered external family-adjustment receipt that binds:
- exact bundle/query/source scope;
- exact report digests for every required member and no others;
- family definition, alpha, adjustment profile and sampling design;
- verifier authority and verification receipt;
- registration time before any member measurement.

This crate checks those fields and verifies that the receipt's claimed familywise qualification does not promote a scalar report that was not already Supported. It retains the alpha, profile ID/digest, registration time, sampling-design receipt, verifier authority/receipt and per-member adjusted-decision receipt. Its maximum v0.1 status is ConfirmatoryReceiptBoundUnverified: the receipt-claimed flag is not authenticated here. A missing or incomplete receipt blocks confirmatory status.

The upstream statistical authority is SYM-RSI-STAT-001 for cluster-aware metric-family correction, with MEL-HEAR-020 / #14373 for action-likelihood and EVSI calibration, and MEL-HEAR-005 / #14026 for performer × source-work sampling design. Do not substitute item-wise independent tests or a one-shot correction for adaptive model selection.

## Claim boundary

Supported means every required scalar property report supports its assigned Preserve/Change obligation for the bound source/output artifacts. ConfirmatoryReceiptBoundUnverified means only that a structurally complete family adjustment receipt is present and bound; it is not authenticated confirmation. It is not a universal musical similarity score, aesthetic judgment or proof outside the declared works, performers, methods and population.
