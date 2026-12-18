# MEL-HEAR-020 — Likelihood calibration and achieved EVSI v0.1

This standalone Rust reference evaluator tests the conditional measurement
likelihoods used by one-step and sequential active-listening policies.

Each source sample may have multiple action forecasts. Forecast identity is the tuple of sample, action and hypothesis; duplicate tuples are rejected, while matched actions on one source sample remain comparable.

## Structural validity is not calibration

A distribution can be finite, normalized and bound to an action while still
being systematically wrong. The evaluator scores held-out forecasts using
mean multiclass negative log-likelihood (NLL), multiclass Brier score,
fixed-width top-label expected calibration error (ECE), maximum occupied-bin
error, and a top-label logistic calibration intercept/slope diagnostic.
Metrics are reported separately by action, hypothesis and environment
stratum. Underpowered strata are explicitly not estimable.

An observed outcome with exactly zero forecast probability yields an
unavailable mean NLL and an impossible-event count. It is not epsilon-clipped
or renormalized. Brier and reliability metrics remain separately reportable.

The logistic fit diagnoses top-label correctness:
logit(P(correct)) = intercept + slope * logit(top_label_confidence).
It is not applied to forecasts and is not multinomial classwise calibration.

The evaluator checks every forecast against a frozen, explicit action outcome vocabulary; a consistently omitted outcome is rejected even if the submitted row vectors are normalized.

## Leakage boundary

Evaluation clip IDs are insufficient for split separation: crops and edits can
share one source master. The evaluator rejects any evaluation source-master
ID that also appears in the calibration/model-selection source-master
manifest. Model, action catalogue, calibration manifest and evaluation
manifest are bound by lowercase SHA-256 identifiers. Digests are syntax-
checked only; source bytes and manifests are not authenticated here.

## Achieved EVSI

For each paired decision trial, achieved loss reduction is baseline realized
loss minus post-measurement realized loss. It can be negative: a real action
can make an individual decision worse. The report compares mean predicted
EVSI with mean achieved loss reduction and reports signed bias and mean
absolute paired discrepancy.

This is a descriptive cohort evaluator, not a causal estimator of treatment
effect. Paired-trial construction and blinded/randomized assignment remain
external design responsibilities.

## Prospective gates

- zero accepted calibration/evaluation source-master overlap;
- zero silent likelihood renormalization or missing-outcome substitution;
- impossible observed events never silently clipped for NLL;
- proper scores exact on deterministic known-answer fixtures;
- underpowered strata reported not estimable;
- predicted EVSI and achieved loss reduction always reported separately;
- held-out action/hypothesis/environment strata visible independently.

ECE is binning-dependent and must always be presented with sample counts,
fixed bin policy, NLL, Brier and domain-level metrics. A pooled ECE alone is
never sufficient.

The evaluator does not fit a production calibration model, execute
measurements, authenticate evidence receipts, prove hypothesis-space
completeness, estimate causal effects, or establish superiority over external
systems.
