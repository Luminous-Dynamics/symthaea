# Rust kernel artifact export and rational manifest bridge

**Status:** research reference implementation, 2026-12-18. Rust API: `rtl_math::artifact_export::export_kernel_json`; example: `examples/export_kernel.rs`; importer: `scripts/build_manifest_from_rust_kernel_export.py`.

## Data path

1. The isolated Rust crate exports state IDs, initial-state indices, every dense transition entry, shortest-roundtrip decimal probability strings, and corresponding binary64 bit patterns. The provenance-enabled API also exports controller ID/digest/semantics, state schema, clock identity/unit/origin, and target-state IDs.
2. The Python importer requires the controller/schema/clock provenance envelope, validates the controller SHA-256 shape and target set, verifies each decimal round-trips to the exported binary64 bits, then reconstructs the exact dyadic rational represented by those bits using the binary64 integer ratio.
3. Each rational row is divided by its exact rational sum. The importer reports `half_l1_renormalization_delta` separately; this is not labeled TV because the unnormalized input vector is not itself a probability distribution.
4. The normalized exact-rational kernel is content-addressed, traversed from all initial states using positive probability edges, and converted into the existing source-scope manifest schema.
5. The report includes the raw Rust export hash, canonical rational manifest hash, kernel/model digest, derived scope digest, reachable/unreachable states, controller provenance, derived target-set digest, and normalization diagnostics.

## Run

```bash
cargo test --all-targets --manifest-path research/recursive-trace-lab/Cargo.toml
cargo run --example export_kernel --manifest-path research/recursive-trace-lab/Cargo.toml > /tmp/rtl-rust-kernel-export.json
python3 research/recursive-trace-lab/scripts/build_manifest_from_rust_kernel_export.py \
  --input /tmp/rtl-rust-kernel-export.json \
  --output-manifest /tmp/rtl-rust-kernel-manifest.json \
  --output-report /tmp/rtl-rust-kernel-report.json \
  --output-bundle-kernel /tmp/rtl-rust-bundle-kernel.json
```

The GitHub Actions workflow performs this same export/import bridge after compiling all Rust targets.

## Why rational normalization is explicit

Rust stores transition probabilities as binary64 values and its constructor permits row-sum error up to `STOCHASTIC_TOLERANCE`. The shortest-roundtrip decimal representation exactly identifies a decimal that parses back to the same binary64 value, but the corresponding exact decimal rationals may not sum to one. For example, the exact dyadic rationals represented by binary64 approximations to 1/3 and 2/3 do not sum to exactly one in real arithmetic.

The importer therefore constructs a mathematically valid rational kernel by dividing each exact binary64 rational by the exact row total. It reports the correction:
`half_l1_renormalization_delta = 1/2 * sum_i |p_i - p_i/sum_j p_j|`.
This is a normalization diagnostic, not a TV distance or a certified error bound. The manifest's exact rational law is the exact-real normalization of the binary64 values exported by Rust, and is the downstream verifier's explicit semantic interpretation. For a formal link to the raw f64 transition semantics, a future artifact contract should bound this normalization/rounding map against the runtime's actual arithmetic and execution semantics.

## Safety and provenance boundary

- Rust state IDs use the `Display` representation and are rejected when those identifiers collide.
- Initial state indices must be non-empty, unique and in range.
- The exporter emits all dense transitions, including zero probabilities, and validates row stochasticity within the crate tolerance.
- The importer requires a dense row over every declared state; it verifies decimal-to-binary64 bit identity, finite [0,1] values, and row-sum tolerance.
- The source scope is derived from the rationalized artifact, not copied from an arbitrary caller-provided list.
- The raw export and canonical manifest hashes must be anchored in trusted build provenance before they are used as deployment receipts.
- The rationalized manifest is a verified representation of the exported decimal values; it is not yet a proof that the Rust f64 execution kernel and rational Markov kernel are behaviorally identical under all paths.
- No new dependencies were added to the research crate. Production Symthaea code was not modified.


## Controller provenance

The preferred API is `export_kernel_json_with_provenance`, which takes a `KernelArtifactProvenance` containing controller ID, externally computed controller SHA-256, controller semantics, state schema, clock identity/unit/origin, and target-state indices. The exporter rejects missing fields, malformed controller digests, duplicate/out-of-range targets, duplicate rendered state IDs and invalid transition rows.

The Python importer derives the kernel/model digest and canonical target-set digest and carries all provenance into the bundle kernel fragment. The integrated assurance-bundle verifier requires the model digest to equal the derived kernel digest and checks that every target belongs to the exported state set.

The example's 64-character controller digest is a fixture sentinel, not a genuine model digest. A real integration must compute the digest from the canonical serialized controller/policy artifact, bind it to build provenance, and verify that root independently. The Rust API cannot infer whether a MarkovKernel was actually induced by the claimed controller; caller-supplied metadata is a declaration until verified against the source policy artifact.

## Environment and calibration validity domain

The provenance envelope additionally requires:
- \`environment_id\` and a 64-character lowercase SHA-256 \`environment_digest\`;
- \`data_epoch\`, identifying the calibration/validation epoch; and
- a 64-character lowercase SHA-256 \`calibration_data_digest\`.

These fields are included in the derived operator-pair contract and its digest. Changing the environment configuration or calibration epoch therefore invalidates the old pair contract and its receipts. This prevents accidental reuse across declared contexts.

This is not a drift detector or a proof that the runtime reported the correct context. The context digest and calibration-data digest must come from trusted deployment/data provenance. If the physical environment drifts while continuing to report the old identity, the cryptographic binding alone cannot discover that change; runtime monitoring and fresh validation remain necessary.
