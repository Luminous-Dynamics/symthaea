# PDOM v0.5 — Evidence Bundle Integrity and Measurement-Context Audit

**Date:** 17 December 2026  
**Maturity:** offline structural/integrity prototype; no scientific, metrological, safety, regulatory or process qualification.

## Why this layer exists

The v0.3/v0.4 contracts bind process passports, study records, calibration references, methods, raw observations, analyses and result receipts. A reference string alone does not prove that the referenced artifact exists, that its bytes remain unchanged, or that a calibration and method are applicable to a given observation.

v0.5 adds an offline evidence-bundle index and verifier. It checks:

- Required artifact IDs and required evidence roles.
- Unique artifact IDs and paths.
- Bundle-relative paths; rejects absolute paths, traversal, symlinks and paths escaping the bundle.
- SHA-256 integrity of each referenced file.
- Provenance-parent resolution and cycle detection.
- A measurement's calibration reference, instrument identity, measurand and calibration validity interval at the observation timestamp.
- A measurement's method reference and declared application-domain/endpoint scope.
- Whether calibration and method artifacts are parents in the raw-data provenance lineage.
- Optional externally supplied SHA-256 pin for the index itself. A pin must be acquired through an independent trusted channel.

## Important disposition meanings

| Disposition | Meaning |
|---|---|
| \`PASS_BUNDLE_INTEGRITY_NOT_QUALIFIED\` | Declared files, hashes and checked relationships agree. This is not proof of author identity, source authenticity, measurement traceability, method validity or treatment performance. |
| \`BLOCKED\` | Required content is absent, altered or not internally applicable (for example, expired calibration or mismatched method scope). |
| \`REJECTED\` | Bundle contains malformed or unsafe structure, duplicate identities, path traversal, provenance cycles or an invalid claim ceiling. |

The word `PASS` is deliberately qualified: it is a *bundle-integrity* pass only. The tool never emits `QUALIFIED`, `SAFE`, `EFFECTIVE`, `SUPERIOR`, `MINERALIZED`, `DETOXIFIED` or `PRODUCTION_RELEASED`.

## Measurement traceability is not an instrument attribute

NIST defines metrological traceability as a property of a measurement result, connected through a documented, unbroken calibration chain, with each link contributing to measurement uncertainty. Having a calibrated device or a calibration certificate alone is insufficient. Traceability also does not by itself guarantee fitness for purpose; uncertainty must be appropriate to the application.

The v0.5 verifier checks only local metadata relationships: instrument/measurand match and calibration validity at the measurement time. It does **not** inspect calibration certificates for authentic issuing authority, SI traceability, uncertainty budgets, calibration procedures, measurement-system analysis or fitness for purpose. A future signed authority registry and expert assessment would be needed for those claims.

## Surface endpoint discipline

The evidence contract should distinguish wettability diagnostics from application performance. ISO 19403-2:2024 describes contact-angle measurement used to determine surface free energy. ISO 2409:2020 explicitly says its cross-cut coating test is not a measurement of adhesion; it assesses resistance to separation. ISO 4624:2023 describes pull-off methods for adhesion of paint/coating systems. None of these alone can replace selection of the actual downstream endpoint (for example, application-specific lap-shear, peel, leak, barrier or aged coating performance).

## Security and authenticity boundary

SHA-256 detects a content mismatch relative to a declared digest. If an attacker can rewrite both an artifact and its index, an unpinned local index can be rewritten to agree with the altered artifact. The optional `--expected-index-sha256` input provides a trust anchor only when the expected digest is obtained independently (for example, a signed release, controlled registry or separately authenticated message).

The current prototype does not verify digital signatures, author identity, time-stamping authorities, revocation, remote URLs, access controls, malware or semantic truth. It never accesses the network. Do not treat it as a secure provenance service or a supply-chain attestation system.

## Run locally

\`\`\`bash
python3 tools/pdom_build_demo_bundle_v0_1.py fixtures/valid_bundle
python3 tools/pdom_receipt_audit_v0_1.py \\
  --index fixtures/valid_bundle/index.json \\
  --root fixtures/valid_bundle
\`\`\`

For an independently supplied index digest:

\`\`\`bash
python3 tools/pdom_receipt_audit_v0_1.py \\
  --index fixtures/valid_bundle/index.json \\
  --root fixtures/valid_bundle \\
  --expected-index-sha256 <trusted-index-sha256>
\`\`\`

Exit codes: `0` = bundle integrity pass only; `2` = blocked; `3` = rejected.

Runtime uses Python standard library only. The JSON Schema can be checked with the optional `jsonschema` dependency.

## Next internal milestones — no partner dependency

1. Add signature verification only after choosing a trust model, key lifecycle, revocation rules and authority policy.
2. Add uncertainty-budget and measurement-system capability receipts; do not equate a calibration date with fitness for purpose.
3. Bind passport revisions to all dependent evidence and implement change-impact invalidation.
4. Add domain-specific role policies for surface, PAW and PFAS while keeping safety gates non-compensatory.
5. Build blinded public-data and synthetic adversarial challenges; freeze source provenance and leakage controls.
6. Benchmark audit latency and scale on large bundles, while preserving deterministic results and fail-closed behavior.

## Sources

- NIST, *Metrological Traceability: Frequently Asked Questions and NIST Policy*: https://www.nist.gov/metrology/metrological-traceability
- ISO 2409:2020, *Paints and varnishes — Cross-cut test*: https://www.iso.org/standard/76041.html
- ISO 4624:2023, *Paints and varnishes — Pull-off test for adhesion*: https://www.iso.org/standard/83350.html
- ISO 19403-2:2024, *Paints and varnishes — Wettability — Determination of surface free energy by contact angle*: https://www.iso.org/standard/87262.html
- Tsoumanis et al. (2026), *From Plasma Settings to Agricultural Dose*: https://doi.org/10.1002/ppap.70259
- Verma et al. (2026), *Advanced oxidation and reduction processes for PFAS treatment: Transformation products, toxicity risks, and detoxification challenge*: https://doi.org/10.1016/j.coesh.2026.100753
