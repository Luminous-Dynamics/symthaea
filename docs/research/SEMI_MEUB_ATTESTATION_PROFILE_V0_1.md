# SEMI-EVIDENCE-RECEIPT-001 — content-bound manufacturing attestation profile v0.1

Issue: #14662. Generic trust owner: D6.3 (#12282 / PR #12283). Traceability model: NIST IR 8536 (2026), including its public reference implementation released 2026-12-16.

**Status: semantic profile and synthetic vectors only.** No DSSE signature, workload-identity validation, SCITT receipt, physical evidence, joint-coverage theorem or production admission is implemented here.

## 1. Purpose

MEUB solvers can prove exact mathematics over supplied inputs. They cannot establish that a support envelope, moment region, population frame, calibration state or sampling design is authentic, current, correctly scoped or statistically justified.

The existing moment-region gate checks references, digest syntax, a qualification enum, a joint-coverage flag and source-inventory completeness. These are structural checks, not authentication. A caller must not make a manufacturing risk result admissible by setting a field, inventing a 64-character hash or asserting a boolean.

## 2. Trust layers

1. **Statement content:** an in-toto Statement/v1 with a manufacturing-specific predicate and immutable subject digests.
2. **Signed envelope and identity:** DSSE signs the exact statement. The maintained D6.3 verifier must validate signatures, trusted issuer/workload identity, role, key validity/revocation and independently supplied expected context.
3. **Transparency:** SCITT/RFC 9943 (or a separately profiled Rekor receipt) establishes registration and supports offline inclusion/consistency checks. Transparency proves registration and log consistency, not physical truth.
4. **Manufacturing scope adapter:** verifies cross-bindings among support, moment region, population, sampling, K1 labels, specification, time and authority. It consumes verified outputs from layers 2 and 3; it does not recreate their cryptography.

### Current D6.3 limitation

D6.3 PR #12283 currently contains a semantic/expected-context verifier only. Its own protocol says it does not verify DSSE signatures, authenticate workload identities, resolve and hash linked statements, verify SCITT/Rekor inclusion, or atomically consume anti-replay challenges. Its Rust tests are authored, not executed.

Thus:
- SEMANTIC_SCOPE_VALID means local shape/cross-field semantics passed. It is **not authenticated** and cannot authorize a production numerical decision.
- VERIFIED_ADMISSION is reserved for a future integration that consumes opaque outputs of a real cryptographic and transparency verifier, then passes the manufacturing content-binding checks.

No boolean or enum in caller JSON may independently grant authentication, authority, freshness, joint coverage or admission.

## 3. Keep claim issuers separate

| Claim family | Expected producer | Signed assertion | Not established by signature alone |
|---|---|---|---|
| Physical measurement | Measurement system / lab | Measurand, value, unit, uncertainty, tool, event, calibration lineage, payload digest | Current calibration or physical truth |
| Calibration/reference | Calibration authority / reference custodian | Certificate, reference identity, revision, scope, validity and uncertainty contribution | Applicability to every measurement |
| Physical support envelope | Process/materials/metrology authority | Applicable support envelope and conditions | That sample extrema are physical bounds |
| Population frame | Data steward / fab information system | Frame identity, digest, cohort, inclusion/exclusion semantics and cutoff | Frame completeness without independent evidence |
| Sampling/audit design | Sampling or audit authority | Policy, randomization receipt, inclusion probabilities and realized selection | Population inference from targeted-only sampling |
| Joint moment region | Statistical authority / independent grader | Joint mean/raw-second-moment region, method, coverage construction, input lineage | Simultaneous coverage without a valid construction |
| K1 qualification | Measurement evidence authority | Label revision, payload, measurement, calibration frontier and disposition | Validity of UNKNOWN/BLOCKED labels |
| Decision authority | Policy authority | Permitted decision class and scope | That the risk estimate itself grants authority |

A signature authenticates the issuer's assertion and the signed bytes under a trust policy. It does not prove the physical assertion true. Coverage assertions remain subject to independent statistical and population/sampling assumptions.

## 4. Predicate and canonical content profile

The machine-readable schemas are:
- SEMI_MEUB_ATTESTATION_PREDICATE_V0_1.schema.json
- SEMI_MEUB_ATTESTATION_EXPECTED_CONTEXT_V0_1.schema.json

Use an in-toto Statement/v1 with predicate type:

https://luminousdynamics.io/attestations/semi-meub-moment-region/v0.1

The predicate is content, not an envelope. DSSE signs the enclosing statement payload. The statement subject digests bind the exact profile payload and required source manifests.

### 4.1 Canonical digests

Canonicalize payloads using RFC 8785 JSON Canonicalization Scheme (JCS), UTF-8, SHA-256, lowercase hex, and domain separation:

SHA256(UTF8(domain) || 0x00 || JCS(payload))

Use separate domain identifiers for support envelope, moment region, population frame, sampling design, K1 label manifest, objective, and the overall attestation predicate. Never hash a display string or unspecified JSON serialization. The verifier retrieves each referenced object, canonicalizes it under the pinned profile, recomputes the digest and compares it. Unavailable required resources block admission.

Version 0.1 represents rational values as reduced numerator/denominator strings with positive denominator. No binary floating-point value is allowed in support or moment-region payloads. Units, measurand, specification and physical conditions are explicit digest-bound fields.

### 4.2 Exact cross-bindings

The joint-region claim binds:
- sorted support values and support-evidence digest;
- exact mean lower/upper and raw-second-moment lower/upper values with units;
- objective identity, specification revision and support-to-loss vector digest;
- population-frame digest, cohort and time window;
- sampling/audit design digest and inclusion-probability evidence where relevant;
- K1 label manifest and nonresponse disposition;
- simultaneous coverage method, revision, level and implementation digest;
- dependency/source manifest and common-cause lineage;
- measurement procedure, instrument, calibration and reference-standard revisions.

Expected context is supplied independently of the statement. A statement cannot define its own authority, expected population, support, policy digest or required producer role.

### 4.3 No bundle-level trust shortcut

An in-toto bundle is a container, not one authenticated aggregate. Verify each DSSE envelope separately, resolve linked statements by digest, check each statement subject and predicate type, then validate the manufacturing cross-links. Do not assume statement order, presence or trust based on adjacency.

If a supplemental document disappears, the core traceability record must still preserve enough pedigree to identify the claim and state that its verification is incomplete.

## 5. Bitemporal traceability

Reuse the NIST IR 8536 distinction between event occurrence time and event recorded time. Manufacturing additionally preserves result availability and qualification time.

For each physical/evidence event bind:
- event_time: when the process/measurement occurred;
- recorded_time: when the record entered the governed system;
- available_time: when the result became available;
- qualified_time: when the exact label/revision attained K1;
- clock_domain_id: time basis and synchronization domain.

Prediction-time admissibility requires every applicable recorded, available and qualification time to be no later than the frozen prediction information cutoff. Retrospective corrections may create a new K1 assessment but cannot become visible to historical predictions before they were recorded and qualified.

Each traceability link binds to the exact resource digest. A digest-shaped string without retrieval and recomputation is insufficient.

## 6. Admission states

| State | Meaning | Numeric manufacturing-risk output |
|---|---|---|
| STRUCTURALLY_INVALID | Schema, canonical content or required-field error | No |
| SEMANTIC_SCOPE_VALID | Local cross-field equality/chronology checks pass; no cryptographic assertion | No |
| SIGNATURE_UNVERIFIED | DSSE signature or identity verification absent/unavailable | No |
| IDENTITY_UNTRUSTED | Issuer, role, workload identity or policy is untrusted | No |
| TRANSPARENCY_UNVERIFIED | Required inclusion/checkpoint consistency is absent or invalid | No |
| REPLAY_OR_STALE | Challenge already consumed, expired, revoked or outside validity | No |
| DEPENDENCY_UNAVAILABLE | Required measurement, calibration, reference, frame or source cannot be resolved | No |
| SCOPE_MISMATCH | Population, support, units, target, region, objective or cutoff differs | No |
| COVERAGE_NOT_JOINT | Upstream receipt does not establish simultaneous coverage | No |
| K1_UNQUALIFIED | Required label is UNKNOWN/BLOCKED/stale/mismatched | No |
| VERIFIED_ADMISSION | External trust checks and manufacturing content bindings pass | Yes, subject to mathematical proof |

The eventual production API should accept an opaque, non-serializable VerifiedMeubMomentRegionAdmissionV1 created only by the trusted adapter after it consumes opaque verified-envelope and transparency-verification handles. It must not accept a raw D6.3 ReceiptValidationReport with valid=true as cryptographic proof.

The pure mathematical solver remains available for synthetic oracles. The admitted production evaluator requires the opaque token.

## 7. K0 / K1

- K0 is the immutable as-issued risk certificate: inputs, admission receipts, support, joint region, population and sampling digests, cutoff, primal witnesses, dual proof and authority scope.
- K1 revalidates current trust/revocation and corrected measurement/calibration/frame dependencies.
- A revoked key or corrected calibration changes current-use status where applicable; it never rewrites K0.
- Impact closure identifies all risk reports depending on changed objects.
- Historical attribution and current-use eligibility remain separate.

## 8. Synthetic semantic test vectors

The JSON vector file contains 8 positive semantic-only cases and 25 negative cases. Positive means only that manufacturing predicate and independent expected context are semantically consistent. It does not mean a DSSE signature, issuer or SCITT receipt has been verified.

Negative cases include mismatched support/region/objective/population/sampling/K1 digests; unit/specification mismatch; unsorted/duplicate support; malformed rationals; marginal rather than simultaneous intervals; missing roles; role collision; unknown workload identity; authority mismatch; invalid bitemporal ordering/cutoff; incomplete inventory; unavailable dependencies; revoked calibration; invalid K1 state; replay; missing transparency proof; and out-of-envelope observation.

Cryptographic vectors (invalid signatures, untrusted keys, SCITT inclusion/checkpoint rollback, replay atomicity and an authorized issuer signing a false physical assertion) must come from D6.3 maintained-library integration, not hand-written mock signatures.

## 9. Acceptance targets

- 100% correct positive/negative classification on the frozen semantic corpus.
- 100% canonical digest replay for each domain-separated object.
- Zero cross-scope promotions.
- Zero numeric admission from a semantic-only validation report.
- 100% event/recorded/available/qualified time-order parity.
- Zero K1 updates from UNKNOWN/BLOCKED/stale/mismatched evidence.
- 100% K0 immutability and K1 impact closure.
- 100% D6.3 verifier parity on identical externally verified envelopes.
- Zero invalid/revoked identity or required transparency proof accepted.
- No cryptographic implementation added to the semiconductor crate.

## 10. Implementation sequence

1. Complete D6.3 maintained-format cryptographic verification; preserve its claim boundaries.
2. Freeze the semiconductor predicate and separately supplied expected-context policy.
3. Implement local canonical digest and cross-field semantic checks with synthetic fixtures.
4. Integrate opaque D6.3 verified handles; do not treat the current semantic CLI report as authentication.
5. Construct the opaque admission token only inside the trusted adapter.
6. Add K0/K1 temporal revalidation and dependency-impact closure.
7. Run signed negative controls and independent security review before production numerical admission.

## 11. Nonclaims

No real fab evidence, trust root, key service, DSSE signature, SCITT receipt, simultaneous coverage theorem, measurement-system qualification, physical support proof, calibrated defect probability, production savings or wafer/recipe authority is supplied. This is a content profile and synthetic semantic test suite only.
