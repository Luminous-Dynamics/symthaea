> **Unimplemented prototype (2026-12-16).** Original path: `crates/domains/symthaea-rea-evidence-verifier/README.md`. Directory contains only README; the README's cargo commands refer to a package with no manifest, src, tests or CLI. Its workflow would invoke failing Cargo commands.
> The commands below are not currently runnable; this file is retained as an implementation specification only.

# Symthaea REA Evidence Verifier

A small Rust CLI for independently checking a downloaded Unblob provider-smoke evidence bundle. It performs no network calls and never executes recovered firmware.

## What it verifies

- The independently supplied source-head SHA matches the receipt's source head.
- The receipt schema and qualification ceiling are exactly the supported Unblob 26.6.4 provider-smoke tier; a provider-only result cannot claim REA CLI/MCP parity, firmware execution, emulation, or device qualification.
- SHA-256 identities of the checked-out normalizer, fixture manifest, oracle, provider-smoke script, and provider-metamorphic script match the source receipt.
- Baseline and mutated input/payload manifests match the actual input and source payload files.
- Raw provider report files and semantic projection files match their receipt digests; two equivalent runs have equal projection digests, while the controlled semantic change has a different digest.
- Extracted payload files match independent expected hashes.
- The provider-metamorphic sub-receipt is byte-bound to the outer receipt and agrees on the report, normalizer, projection, and 64-variant count.
- Receipt and digest-manifest inputs are regular files, symlinks are rejected, and JSON receipts have bounded read sizes.

## Build and test

From the Symthaea workspace:

    cargo fmt --check --package symthaea-rea-evidence-verifier
    cargo test -p symthaea-rea-evidence-verifier

## Verify a downloaded artifact

Unzip the artifact from [the pinned provider workflow](https://github.com/Luminous-Dynamics/symthaea/actions/workflows/rea-provider-smoke.yml). Check out the exact source head named by that run, then execute:

    cargo run -p symthaea-rea-evidence-verifier -- \
      --artifact-dir /path/to/rea-unblob-26.6.4-provider-evidence \
      --source-root benchmarks/rea-determinism/v1 \
      --expected-head 40_HEX_SOURCE_HEAD

The verifier emits deterministic JSON with `verification_mode: integrity-consistency-only`. To additionally compare the raw receipt to an independently recorded receipt SHA-256, supply:

    --expected-receipt-sha256 TRUSTED_RECEIPT_SHA256

That produces `verification_mode: receipt-digest-anchored` only when the digest matches. The digest must come from a separately trusted channel (for example, a recorded CI run summary); computing it from the same untrusted artifact does not create an independent trust anchor.

## Claims ceiling

This checks internal consistency and file digests, not authorship or a digital signature. A malicious party able to rewrite every artifact file and its receipt can construct a new self-consistent bundle; an independent receipt digest or signed CI attestation is needed to anchor it. Even anchored, the evidence only qualifies one pinned Unblob CLI smoke on inert generated fixtures. It does not establish that extraction is complete for arbitrary firmware, that recovered content is safe, that REA CLI/MCP parity passed, or that a device's behavior was reproduced.
