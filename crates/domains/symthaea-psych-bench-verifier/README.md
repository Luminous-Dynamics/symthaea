# PsychBench Selective-Prediction Receipt Verifier

This package is a separate Rust implementation of selective-prediction v0
artifact checks. It deliberately does not depend on symthaea-psych-bench.
Its DTOs, manifest validation, receipt transition checks, aggregate
recomputation, and BLAKE3 serialization path are independently maintained.

Run it with three explicit inputs:

    cargo run --locked --package symthaea-psych-bench-verifier -- manifest.json report.json cost-model.json

A successful result means the manifest and report agree under this verifier's
v0 schema, ordered receipts satisfy the one-clarification transition rules,
action costs match the supplied cost model, and all aggregates recompute.
It is not a signature, authenticated provenance proof, or proof of producer
identity: the BLAKE3 digests are unkeyed. Authenticity requires a separately
managed signing key and signed, versioned artifact envelope.

The verifier is intentionally strict: unknown JSON fields fail closed, the
scenario and generator versions are pinned, and schema changes require an
explicit verifier update. Mutation tests recompute the unkeyed report digest
after tampering, demonstrating that semantic reconciliation—not only the
digest—rejects changed aggregates and reordered receipts.
