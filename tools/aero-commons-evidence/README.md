# Aero-commons Evidence Validator

Standalone Rust tool for the structural and selected semantic checks of Aero-commons lifecycle evidence.

This tool is intentionally an isolated Cargo workspace. It does not require Cargo to enumerate the main Symthaea workspace.

## Run

From the repository root, with Rust 1.94 or newer:

```bash
cargo test --manifest-path tools/aero-commons-evidence/Cargo.toml
cargo run --manifest-path tools/aero-commons-evidence/Cargo.toml -- \
  --schema schemas/aero-commons/evidence-record-0.1.schema.json \
  --fixtures schemas/aero-commons/fixtures

# For one connected bundle of positive-named records:
cargo run --manifest-path tools/aero-commons-evidence/Cargo.toml -- \
  --schema schemas/aero-commons/evidence-record-0.1.schema.json \
  --bundle path/to/evidence-bundle

# Generate and audit a new, deterministic, synthetic component lifecycle bundle:
cargo run --manifest-path tools/aero-commons-evidence/Cargo.toml -- \
  --schema schemas/aero-commons/evidence-record-0.1.schema.json \
  --write-demo /tmp/aero-commons-component-lifecycle-demo
```

The CLI prints a JSON report and exits:
- `0` when all positive and negative fixtures match their expected outcome;
- `1` when one or more fixtures do not match their expected outcome;
- `2` for invocation, file, schema-compilation or I/O errors.

The schema is compiled offline. External `$ref`, `$dynamicRef` and `$recursiveRef` targets are refused. Draft 2020-12 `format` checks are enabled so `date-time` is an assertion rather than annotation-only.

## What it checks

1. Draft 2020-12 schema compilation.
2. Offline-only schema references.
3. RFC 8785 canonicalization of untrusted JSON text, including duplicate-key and trailing-data rejection.
4. I-JSON-compatible numeric constraints.
5. Schema validation of each positive and negative fixture.
6. Initial semantic checks:
   - `supported` assertions require verified evidence and at least one artifact;
   - v0.1 refuses `SUPPORTED` claims above `research` because cryptographic signer, authority and domain-specific independent-verification resolution are not implemented;
   - every record with `verification.state=verified` must have a matching domain-separated payload digest and at least one evidence artifact;
   - `regulatory_approval` claim level requires an `external_approval` record structurally, but v0.1 refuses every `external_approval` record until signature and regulatory-authority trust resolution is implemented.
7. Bundle mode (`--bundle DIRECTORY`) additionally:
   - accepts only positive-named JSON records;
   - requires dependencies of supported claims and external-approval records to be present in the same supplied bundle;
   - compares every `required_digest` with the referenced record's canonical payload digest;
   - requires dependency evidence to be verified and, when the dependency itself has a claim status, supported;
   - rejects duplicate dependency edges and dependency cycles;
   - verifies every referenced artifact's exact bytes, size and SHA-256 against the content-addressed offline store at `artifacts/sha256/<digest>`;
   - requires the URI `artifact://sha256/<digest>` to match the declared digest, refuses unsupported URI forms, symlinks and paths escaping the bundle root.


## Synthetic component lifecycle demonstration

The `--write-demo DIRECTORY` command writes a new bundle and audits it immediately. The directory must not already exist. It generates 15 linked records covering:

1. synthetic aircraft configuration baseline;
2. component design definition and revision;
3. material specification and material-lot receipt;
4. manufacturing process plan and execution on one synthetic serial;
5. measurement-device calibration;
6. dimensional measurement and separate independent inspection;
7. component evidence acceptance;
8. installation into a named synthetic configuration and position;
9. maintenance task event and closed work order;
10. post-maintenance functional test;
11. a research-level return-to-service evidence-completeness claim.

Every record has its own JSON evidence artifact in a content-addressed store. The generator computes artifact-byte SHA-256, exact byte size, detached domain-separated JCS payload digest, and dependency payload digests. The bundle audit then reopens and verifies the stored artifact bytes and graph edges. The synthetic fixture intentionally does not contain an external approval, actual maintenance release, aircraft serial, real material certificate, qualified process, or physical measurement.

For this demo only, `verification.state=verified` means the synthetic record, artifact bytes, and declared graph pass the software fixture checks. It does not mean the underlying physical or engineering proposition has been independently verified. The final claim ceiling is `research` and the authority scope explicitly excludes regulatory and maintenance-release authority.

## Digest contract

The canonical payload is the record object with the complete top-level `integrity` member removed.

```text
canonical_payload = JCS(record_without_integrity)
signing_input = UTF8("AERO-COMMONS-EVIDENCE-V0.1") || 0x00 || canonical_payload
payload_digest = SHA-256(signing_input)
```

The standalone manifest pins `reallyme-codec-jcs = 0.4.9`, `jsonschema = 0.66.1`, `serde_json = 1.0.150`, and `sha2 = 0.10.9`. The JCS raw-text path is used before materializing a Serde JSON value so duplicate names and unsafe integer tokens are rejected before information can be lost. Keep the standalone workspace free of dependency feature unification that enables `serde_json/arbitrary_precision` unless that combination is separately qualified.

The `payload_digest` and signature list are stored in `integrity`, but are not part of their own digest/signature payload. This avoids self-reference. Artifact-byte digests are calculated separately over exact artifact bytes.

The Rust helper verifies the SHA-256 payload digest only. It does **not** verify digital signatures, resolve signing keys, evaluate key revocation/delegation, prove reviewer independence, or authenticate regulatory authority. Accordingly, v0.1 accepts `SUPPORTED` only at `research` level and refuses all external-approval records. Higher claim ceilings may be added only with a tested signature/trust resolver and domain-specific verification policy.

## Deliberate limitations

This is evidence-envelope infrastructure, not an aircraft engineering solver, an airworthiness tool, a certification tool, a production-quality approval system, or a maintenance release system. Passing these fixtures does not establish physical truth, safety, model validity, or regulatory compliance.

Fixture names encode expected outcomes:
- `evidence-record-positive*.json` must validate;
- `evidence-record-negative*.json` must not validate.

All repository fixtures and the generated component-lifecycle demonstration are synthetic. They must never be presented as measurements or aircraft test results. Bundle mode validates only the records supplied; it does not prove that the bundle is complete relative to an external aircraft configuration, technical baseline, or regulatory dossier.
