# MEL-HEAR-023 — Compositional non-compensatory musical claims v0.1

**Status:** Rust evaluator, two schemas, a synthetic multi-property fixture, and exact-head CI job authored. Exact-head Rust qualification pending; no real-audio bundle result is claimed.

## Motivation

MEL-HEAR-022 / #14388 correctly makes a scalar property-effect case the atomic unit. Real tasks, however, are often bundles of obligations. A remix can be required to preserve chord quality and groove while deliberately changing lead timbre. A single average similarity score can pass the remix even when the chord progression is damaged.

MEL-HEAR-023 composes independently qualified scalar reports into a typed contract. Required obligations are non-compensatory: every required property must pass.

## Paradigm: contracts rather than similarity averages

Each property member has one of four roles and binds its own canonical property-query digest; that digest must exactly match the embedded MEL-HEAR-022 scalar report:

| Role | Meaning | Required? | Expected effect |
|---|---|---:|---|
| Preserve | A musical property must remain equivalent | Yes | Invariant |
| Change | A specified musical property must meaningfully change | Yes | Non-invariant or equivariant |
| Allowed | Change is permitted but earns no success credit | No | Any |
| Monitor | Report the property without gating the claim | No | Any |

V0.1 admits one member per property ID per bundle. Duplicate member IDs and duplicate property IDs are rejected. The bundle is bound to one exact source/output artifact pair and one source-scope digest.

## Non-compensatory aggregation

For required members:
- Contradicted member → bundle Contradicted.
- Otherwise, Ambiguous / NotEstimable / Invalid member → bundle Indeterminate.
- Every required member Supported → logical bundle Supported.

No weighted average, majority vote, score normalization, or high-performing optional property can compensate for a required-property failure. Allowed and Monitor properties remain visible in the report and are excluded from the required denominator.

## Confirmatory family control

The logical all-of result is separate from confirmatory qualification. Multiple property tests increase the chance of at least one false acceptance unless their joint family is accounted for. V0.1 will not call a receipt ConfirmatoryQualified: its highest status is ConfirmatoryReceiptBoundUnverified, because a digest-shaped verifier receipt is not cryptographic authentication.

A confirmatory family receipt binds:
- exact bundle ID, canonical query and source scope;
- exact required scalar report digests;
- frozen family definition and preregistration;
- family-wise alpha and adjustment profile digest;
- sampling-design receipt;
- external verifier authority and verification receipt;
- registration time preceding every measurement.

The evaluator verifies membership completeness, identity, exact per-member property-query binding, preregistration strictly before the earliest member measurement, and the no-promotion rule (family adjustment cannot turn an unsupported scalar report into a qualified member). It does not implement Holm or simultaneous interval construction and does not authenticate signatures. These remain owned by the existing general statistical authority (SYM-RSI-STAT-001) and the crossed source-work/performer inference work (#14019/#14026). A missing, stale or incomplete family receipt blocks confirmation.

A one-shot Holm correction does not fix adaptive selection over generations, properties or candidate models. Such searches require a fresh held-out confirmation family or a separately registered anytime-valid correction.

## V0.1 implementation

Standalone crate:
`research/melothaea-compositional-claim-bundles-v0-1/`

Schemas:
- `benchmarks/mel/schemas/mel-hear-023-claim-bundle-case-v0-1.schema.json`
- `benchmarks/mel/schemas/mel-hear-023-claim-bundle-report-v0-1.schema.json`

Fixture:
- `benchmarks/mel/fixtures/mel-hear-023-remix-contract-v0-1.json`

The evaluator:
- imports the MEL-HEAR-022 report type and recomputes the SHA-256 of every scalar assessment payload;
- binds each member's property ID to the scalar report property ID;
- binds all member reports to the bundle's exact source/output artifact digests;
- enforces role/effect compatibility and unique member/property IDs;
- composes the required members using strict all-of semantics;
- validates confirmatory receipt membership, preregistration time, alpha, query/scope and verifier bindings;
- refuses family-wise promotion of a scalar report not already Supported;
- canonicalizes members by member ID and emits a deterministic report digest.

The family receipt is a contract from an external authority. Its presence and matching digests do not by themselves authenticate the signer or prove that the underlying adjustment algorithm is statistically correct.

## Tests and benchmark targets

The source currently authors 25 positive/adversarial tests:
- all-required Preserve + Change conjunction;
- one-member contradiction defeats the whole contract;
- ambiguous and underpowered obligations produce Indeterminate;
- Allowed and Monitor do not gate success;
- role/effect mismatch rejection;
- scalar report payload substitution, property-query substitution and duplicate ID rejection;
- order-invariant deterministic report digest;
- confirmatory mode blocked without family receipt;
- exact family coverage produces only a receipt-bound-unverified status;
- missing member, late/between-member registration and source/query/scope substitution controls;
- no family-wise promotion and no authenticated-confirmation claim;
- zero required members rejected;
- unknown field rejection.

Prospective gates (not results):
- 100% correct aggregation on deterministic fixtures;
- zero false bundle acceptance on any required-member failure control;
- zero confirmatory support without complete family-adjustment evidence;
- no compensatory score can override a required contradiction;
- report false acceptance versus mean/weighted score baselines on adversarial bundles.

## SOTA and industry benchmark plan

Keep official MusicListenBench v1.0 unchanged. Add a separately registered multi-property contract suite with paired FLIP/STAY and multi-property obligations.

MusicListenBench (22 Nov 2026) reports a model at 99.0% clean rendered accuracy but a 25.7% false-STAY flip rate, and 27/42 same-chord real strum pairs classified as different. This is the reason to measure contract-level false acceptance and worst-property outcomes instead of merely average similarity. Its maintainers also distinguish self-reported from reproduced results. See https://arxiv.org/abs/2611.29375 and https://amaai-lab.github.io/MusicListenBench/.

Compare:
1. Mean/weighted similarity (unsafe comparator).
2. Minimum member score without typed uncertainty.
3. All-of over unadjusted scalar dispositions.
4. Typed all-of with family adjustment.
5. Expert musician adjudication under the identical obligation contract.

Key metrics:
- bundle false-acceptance and missed-valid rates;
- per-property and per-role risk/coverage;
- worst required-property error;
- ambiguous/not-estimable coverage;
- family-wise false acceptance;
- adaptive-selection false acceptance on fresh holdouts;
- evidence substitution rejection;
- latency, compute and human review cost per qualified bundle.

## Ownership

- #14388 / MEL-HEAR-022 — atomic scalar property-effect reports.
- #12367 / MEL-MR-EVAL-044 — instruction-to-edit-plan grounding, target occurrences and protected-region scope; this bundle consumes its resolved edit obligations, not its parser or planner.
- #11318 / MUSE-EVAL-008 — paired edit-preservation and temporal-control benchmark, retaining its independent symbolic/performance/audio/human scorecards.
- #14385 / MEL-HEAR-021 — multi-resource active-listening policies.
- #14019 / #14026 — work-clustered and crossed performer × source-work inference.
- SYM-RSI-STAT-001 — generic cluster-aware metric-family correction; this evaluator consumes its receipt.
- #14365 / #14367 — set-valued musician reference envelopes.
- #14335 / #14337 — temporal source/event graphs and identifiability.
- #10417 — benchmark and external comparison ledger.

## Claim boundary

A logically Supported exploratory bundle means all required scalar reports support their assigned obligations. A ConfirmatoryReceiptBoundUnverified bundle has a structurally complete, pre-measurement family-adjustment receipt from an external authority, but this v0.1 crate does not authenticate the authority or independently verify the correction. Neither claim is universal musical identity, aesthetic merit, or generalization beyond the registered data, works, performers, method, sampling design and family.
