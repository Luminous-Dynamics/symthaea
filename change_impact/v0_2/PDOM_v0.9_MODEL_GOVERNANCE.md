# PDOM v0.9 — governed change-impact models and stress validation

**Date:** 17 December 2026  
**Status:** synthetic local implementation; no actual organizational approval, cryptographic verification or production release.

## Why v0.9 exists

The v0.7 dependency-closure engine computes impact correctly relative to the supplied graph. That is not enough for operational use: an omitted edge or misclassified scope can cause a false-unaffected result. v0.9 makes model ownership, review cadence, change inventory coverage and approval evidence explicit, then requires external digest pins for both the model and its separate approval record.

This changes the model from a graph that happens to exist into a versioned, reviewed, expiring configuration baseline whose exact bytes are pinned before they may influence impact decisions.

## New model requirements

- Model owner, accountability role, change-control policy reference, revision, effective date and expiry.
- Each changed-property mapping has an impact domain, mapping owner, rationale, review receipt, severity, last-review date and due date.
- Each evidence node has an accountable owner, evidence type and source reference.
- Each claim has a named authority and requalification-gate reference.
- A coverage declaration binds the change inventory, review scope, owner attestation, review timestamp and expiry. Unknown properties are required to block all claim decisions.
- A separate approval record binds the exact model ID, revision and SHA-256; has an effective interval; requires distinct reviewers and explicit authority roles; and records reviewer, authority, review, signature and approval-time references.
- The CLI requires externally supplied SHA-256 pins for both model and approval record, plus an explicit evaluation timestamp.

A hash calculated from the files in a local fixture is only a reproducibility example, not an independently trusted pin. In a real deployment the expected hashes must come from an authenticated, independently controlled release or approval channel.

## What the verifier actually establishes

It checks:
1. Model and approval file hashes equal the externally provided pins.
2. The approval record binds the same model ID, revision and digest.
3. Model and approval validity intervals contain the explicit evaluation time.
4. Each scope mapping has owner/rationale/review metadata and is not past its review deadline.
5. Evidence and claim records carry owner/authority/gate references.
6. Reviewer references are distinct, the declared role quorum is present, approval timestamps are not in the future, and at least one reviewer declares independence from model authoring.
7. Unknown change paths remain fail-closed.
8. The governed evaluator binds the exact model bytes, approval bytes, source change-event bytes, normalized internal change projection digest, and originating source-event reference separately.

The resulting status explicitly states:
- DIGEST_PIN_MATCHED_REVIEW_REFERENCES_PRESENT_NOT_AUTHENTICATED
- DECLARED_OWNER_AND_SCOPE_REVIEW_METADATA_PRESENT_NOT_AUTHENTICATED

The verifier does not authenticate reviewer identities, authority, cryptographic signatures, revocation, timestamps from trusted authorities or referenced review documents. It does not establish model completeness. A syntactically valid but incorrect scope mapping can still be approved and produce a false-unaffected result. v0.9 makes that assumption explicit and reviewable; it does not mathematically eliminate it.

## Residual false-unaffected counterexample

A frozen negative test deliberately misclassifies the substrate.material_lot change as belonging to the PAW biological domain and moves the surface domain to a different declared property. The program then invalidates PAW and labels the surface claim UNCHANGED_BY_DECLARED_CHANGE_NOT_REQUALIFIED. That output is wrong relative to the true material-lot dependency—but it is internally consistent with the wrong approved model.

This test is intentionally retained. It demonstrates that owner fields, approval hashes and reviewer metadata do not substitute for an independent audit of dependency completeness. The operational target must include a measured false-unaffected rate on real, independently adjudicated change histories; the aspirational critical false-unaffected target remains zero.

## Graph stress and metamorphic tests

The local v0.9 suite has 35 passing tests. It includes:
- Exact transitive closure in chains of 5,000 and 10,000 evidence nodes.
- Monotonicity: adding another changed property cannot remove prior invalidations.
- Unrelated-branch preservation where dependency structure says the branch is not affected.
- Exact closure so unrelated siblings are not invalidated without a dependency path.

Local microbenchmark (Python 3.13.5, Linux x86_64, one machine, warm-up excluded):

| Evidence DAG | Median runtime | Nearest-rank p95 | Nodes invalidated |
|---:|---:|---:|---:|
| 1,000 | 4.963 ms | 45.137 ms | 1,000 |
| 5,000 | 27.348 ms | 70.251 ms | 5,000 |
| 10,000 | 56.095 ms | 104.122 ms | 10,000 |
| 50,000 | 446.890 ms | 555.611 ms | 50,000 |

Tail variation is material. These are single-machine Python synthetic graph measurements, not a comparison against graph databases, incremental build systems, qualification platforms or an industry SOTA. No production throughput claim follows.

## Standards context

ISO 10007:2017 describes configuration-management guidance across responsibilities/authorities, planning, identification, change control, status accounting and audit. As of 17 December 2026, ISO's catalogue shows the edition-4 committee draft (ISO/CD 10007) under development, with consultation initiated on 14 December 2026; it is not a published replacement yet. PDOM should monitor it but should not claim conformance to a draft. Sources: https://www.iso.org/standard/10007 and https://www.iso.org/standard/92170.html.

NIST SP 800-171 Rev. 3's configuration-management family includes maintaining a controlled baseline and reviewing/approving changes; NIST SP 800-53 CM-03 specifies change-control decision documentation, implementation, retention and monitoring. These are useful design patterns for governance controls, not a claim that PDOM is compliant or that plasma equipment falls under those security regimes. Sources: https://nvlpubs.nist.gov/nistpubs/SpecialPublications/800-171r3/NIST.SP.800-171r3.html and https://www.fedramp.gov/2026/reference/rev5-control-guidance/.

## Local result

- 34 v0.9 governance, pin, role-quorum, review-expiry, graph-stress and schema tests.
- 5,000- and 10,000-node graph stress.
- Deliberate scope-misclassification false-unaffected counterexample.
- Three Draft 2020-12 schemas and synthetic fixtures.
- Overall local suite: 137/137 across v0.5, v0.6/v0.8, v0.7 and v0.9.
- 17/17 artifacts verified in the integrated synthetic telemetry bundle.

See the benchmark manifest and scale-benchmark-results.synthetic.json.

## Run

From the kit root:

    python3 -m unittest discover -s change_impact/v0_2/tests -v
    python3 change_impact/v0_2/bench_change_impact_v0_2.py
    python3 change_impact/v0_2/pdom_change_impact_v0_2.py \
      --model change_impact/v0_2/fixtures/governed_model.synthetic.json \
      --approval change_impact/v0_2/fixtures/approval_record.synthetic.json \
      --change change_impact/v0_2/fixtures/change_event.synthetic.json \
      --expected-model-sha256 <externally-trusted-model-digest> \
      --expected-approval-sha256 <externally-trusted-approval-digest> \
      --evaluation-time 2026-12-17T12:00:00Z

The included fixture-hash file reproduces a local example only; it must not be mistaken for a trusted authority channel.
