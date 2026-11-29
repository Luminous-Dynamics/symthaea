# MEL-HEAR-022 — Independent musical property-effect evaluation v0.1

**Status:** source implementation and synthetic known-answer fixture authored; exact-head Rust qualification pending. No real-audio evaluation result is claimed.

## Why this layer exists

MEL-HEAR-012 (#14282) gives the intervention a strong provenance contract. It binds exact input/output bytes, transform parameters, implementation, environment, seed and sample scope. However, its own claim ceiling is correct: validating an intervention receipt does not show that the intervention produced the expected musical effect.

MEL-HEAR-022 is the downstream evaluator between a validated intervention receipt and a musical claim. It consumes:
- exact source and materialized output artifact identities, with the intervention manifest's target-property identifier equal to the evaluated property;
- upstream intervention manifest, execution receipt and validation report digests;
- separately verified source/output evidence windows;
- one task-indexed target property and canonical query;
- an independently prepared paired measurement summary;
- a pre-registered decision rule and margin authority.

It returns a property-relative disposition, not a universal audio similarity score.

## Paradigm: correctness of the effect is a separate axis from integrity of the experiment

Three claims must remain separate:

1. **Intervention integrity:** Did the exact declared operation produce the bound output bytes? MEL-HEAR-012.
2. **Measurement integrity:** Are the exact source/output windows and analysis outputs bound to the correct artifacts? Audio evidence-window owner.
3. **Property-effect support:** Does the uncertainty interval satisfy the target property's pre-registered invariant/equivariant/non-invariant rule? MEL-HEAR-022.

A valid intervention receipt can coexist with a contradicted musical effect. A plausible output can coexist with invalid provenance. Neither should be laundered into success.

## Equivalence is not a failed difference test

Let Δ be the paired output-minus-source change for the queried scalar property, and m > 0 be the smallest effect size of interest (SESOI), chosen before outcome measurement.

### Invariant

Support only when the entire confidence interval [L,U] is inside [-m,+m]:

`L ≥ -m and U ≤ +m`

If it lies fully outside on one side, the declared invariant is contradicted. If it crosses a boundary, the result is ambiguous.

### Non-invariant

Support only when the interval is strictly outside the equivalence region:

`L > +m or U < -m`

An interval wholly inside the equivalence bounds contradicts the claimed meaningful change. Boundary-crossing results are ambiguous.

### Equivariant

For a frozen property map predicting Δ*, and tolerance τ > 0, support only when the full interval lies inside:

`[L - Δ*, U - Δ*] ⊆ [-τ,+τ]`

The transform's map is query-relative. A transposition may be equivariant for root pitch while invariant for interval sequence; those require separate property cases.

### Not estimable / invalid

Underpowered evidence, OOD measurement, missing support or declared non-estimability must not be coerced into invariance. Structural mismatches, source substitution, changed windows, unit mismatch, post-hoc margin changes and non-primary analysis selection are rejected.

## Preregistration and uncertainty contract

The case binds:
- SESOI/margin authority digest;
- preregistered protocol digest and registration timestamp;
- expected confidence level;
- primary analysis selection protocol digest;
- measurement method, configuration, calibration, uncertainty and dependence-design digests;
- source/output estimates, paired delta and confidence interval;
- observation count, effective sample size, independent work count and independent performer-session count;
- timestamp of measurement acquisition.

The measurement layer must compute uncertainty using a dependence-aware procedure appropriate to the sampling design. Repeated crops, frames, events or transforms from one work or performer are not independent people/works. #14019 owns the work-clustered paired interval; #14026 classifies work-disjoint, nested, crossed or descriptive-only performer×work designs and owns the corresponding inference profile. This evaluator does not calculate standard errors or certify those methods; it checks that the chosen method/design is identified and that the reported interval is internally consistent.

The SESOI is domain-specific. The authority must justify the smallest musically meaningful effect for the exact property, task and unit. Do not use one global tolerance for chord quality, pulse rate, relative pitch, loudness, spatial cues and timbre.

The input confidence level is part of the preregistered rule and must equal the supplied interval's level. The measurement must also declare itself as the preregistered primary analysis under a bound selection protocol; a post-hoc metric cannot replace it. Confidence cannot be lowered after seeing an interval to force a Support disposition. For classical TOST at α=0.05, a 90% two-sided interval is a familiar equivalent CI procedure; the contract leaves the exact level to a frozen protocol and reports it explicitly.

## V0.1 implementation

Standalone crate:
`research/melothaea-property-effect-evaluator-v0-1/`

Schema and synthetic fixture:
- `benchmarks/mel/schemas/mel-hear-022-property-effect-case-v0-1.schema.json`
- `benchmarks/mel/fixtures/mel-hear-022-pulse-rate-stay-v0-1.json`
- `benchmarks/mel/schemas/mel-hear-022-property-effect-report-v0-1.schema.json`

The evaluator:
- checks source/output artifact and evidence-window lineage;
- checks effect class against the validated upstream intervention result;
- requires identical property, unit and scale in case and measurement;
- checks margin/tolerance and confidence level were frozen before acquisition;
- rejects a non-primary or post-hoc selected method for the main disposition;
- checks that source/output point estimates match the paired difference and that the interval contains that difference;
- computes Supported / Contradicted / Ambiguous / NotEstimable / Invalid using the frozen rule;
- emits a deterministic report digest over the full evidence and method lineage.

It is one scalar property per case. Secondary properties and methods must be separately declared and must not silently replace the preregistered primary case.

## Known-answer and adversarial test plan

The Rust source currently authors 23 tests:
- invariant interval inside the SESOI;
- invariant interval outside the SESOI;
- wide near-zero interval is ambiguous, not “same”;
- non-invariant interval beyond the SESOI;
- non-invariant interval inside the SESOI;
- non-invariant boundary overlap;
- equivariant interval matches expected map;
- equivariant interval contradicts map;
- underpowered and OOD cases return NotEstimable;
- margin registration after acquisition is rejected;
- wrong output artifact, manifest-target property substitution and wrong measurement property are rejected;
- interval not containing the paired estimate is rejected;
- inconsistent source/output/delta arithmetic is rejected;
- deterministic report digest replay;
- unknown input fields are rejected.

Prospective evaluator gates:
- 100% correct outputs on deterministic synthetic known-answer cases;
- zero invariant acceptance when the full interval is not inside the SESOI;
- zero non-invariant acceptance without the entire interval outside SESOI;
- zero acceptance of post-hoc confidence level, margin, method or analysis selection;
- 100% fail-closed rejection of wrong source/output/window/method/calibration bindings.

These are software qualification objectives, not real-world model scores.

## Benchmarks and external comparison

MusicListenBench (arXiv:2611.29375, 22 Nov 2026) illustrates the exact failure this evaluator is designed to prevent: its authors report 99.0% clean-pair accuracy for a post-trained model but a 25.7% false-STAY flip rate, and 27/42 same-chord two-strum real pairs called different. The paper's clean/FLIP/STAY benchmark should remain unchanged; MEL-HEAR-022 can separately evaluate the target-effect evidence produced by a candidate analysis system.

MVSep's 2026 Quality Checker likewise argues against collapsing performance into one separation metric: Bleedless and Fullness separate unwanted source leakage from recovered target completeness. Melothaea applies the same vector discipline to musical-property claims: effect support, source attribution, interval grounding, calibration, abstention and provenance remain distinct.

External references:
- MusicListenBench: https://arxiv.org/abs/2611.29375
- Equivalence testing / TOST primer: https://pmc.ncbi.nlm.nih.gov/articles/PMC5856600/
- 2026 practical-equivalence / SESOI tutorial: https://pmc.ncbi.nlm.nih.gov/articles/PMC13486523/
- MVSep Quality Checker: https://reference-global.com/article/10.5334/tismir.366

## Integration owners

- #14282 — intervention manifests and receipts.
- #14227 — auditory multi-view evidence substrate.
- #13815 — exact materialized PCM evidence windows.
- #14365 / #14367 — set-valued human reference envelopes.
- #14030 / #13908 — independent musician annotations and property-relative musical identity.
- #14019 / #14026 — paired work-clustered and crossed performer×source-work inference; the evaluator consumes their qualified interval summaries rather than inventing an item-wise independence assumption.
- #14335 / #14337 — source/event hypergraphs and identifiability.
- #14373 — calibrated likelihoods / achieved EVSI.
- #10417 — external benchmark and reproducibility ledger.

## Claim boundary

A Supported result establishes that a supplied interval meets a frozen property-specific statistical rule on a declared evidence domain. It does not establish that the chosen property is culturally universal, aesthetically meaningful, or correctly selected by the system. It does not certify the upstream interval calculation, data rights, reviewer authentication, or truth outside the declared split/domain.
