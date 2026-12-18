# MEL-HEAR-020 — Likelihood calibration and achieved EVSI v0.1

## Why this exists

MEL-HEAR-014 selects an action using the EVSI of a supplied likelihood table.
That does not establish that the table predicts real outcomes. MEL-HEAR-018
can plan a sequence from those tables but remains vulnerable to
overconfidence, domain shift, shared-source leakage and cost-model error.
MEL-HEAR-021 checks independent resource limits, but cannot make a
miscalibrated probability model trustworthy.

This evaluator scores conditional forecasts against held-out observations
and compares predicted EVSI with realized decision-loss reduction.

## Core contract

Each held-out forecast binds sample, source master, action, hypothesis,
environment stratum, complete action outcome support, predicted probabilities
and observed outcome. Action outcome vocabularies must remain stable across
hypotheses and environments. Probabilities must be finite, in [0,1], and sum
to one within a fixed tolerance. No renormalization is performed.

Evaluation source masters must be disjoint from the source-master set used
for fitting, calibration and model selection. Clip-level separation is not
sufficient when multiple clips derive from one source master.

The request carries the full sorted outcome vocabulary for every action from the frozen action catalogue. Each forecast must match that exact vocabulary, so a model cannot silently omit a rare class and then normalize the remaining classes.

## Metrics

1. Multiclass negative log-likelihood; an observed zero-probability event
   yields unavailable mean NLL and an explicit impossible-event count.
2. Multiclass Brier score as the sum of squared class errors.
3. Fixed-width top-label ECE and maximum occupied-bin error.
4. Top-label logistic calibration intercept and slope where count, outcome
   variation and numerical conditioning permit. This is not multinomial
   per-class calibration.
5. Every metric stratified by action, hypothesis and declared environment;
   underpowered strata remain not estimable.
6. Predicted EVSI versus achieved realized decision-loss reduction, including
   signed bias and paired absolute discrepancy.

## Experimental design

- Freeze model/action digests, calibration method, outcome vocabulary, ECE
  binning and score definitions before touching the evaluation cohort.
- Split by complete source masters and works; hold out performers/sessions,
  instruments, rooms, renderers/devices, channels and intervention families.
- Preserve calibration/evaluation manifests and rights/consent lineage.
- Report action, hypothesis and environment strata separately. Do not pool
  sparse strata to manufacture a passing ECE.
- For achieved EVSI, use paired trials under a preregistered randomized or
  otherwise justified counterfactual design. A raw before/after difference
  without a valid counterfactual is descriptive, not causal.
- Compare raw likelihoods, a declared calibration baseline, one-step EVSI,
  finite-horizon scalar planner, entropy-per-cost, fixed schedules and a
  bounded exact oracle on synthetic cases.
- Join measured costs to MEL-HEAR-021 receipts; nominal FLOPs do not replace
  actual wall/CPU/memory/GPU/energy/review evidence.

## Prospective qualification targets

These are requirements to test, not results:

- 100% rejection of malformed, incomplete or unbound outcome tables;
- 100% exact recovery on deterministic synthetic outcome frequencies;
- top-label ECE <= 0.05 and calibration slope in [0.9, 1.1] on adequately
  powered, preregistered held-out strata;
- predicted-versus-achieved EVSI absolute bias <= 0.05 decision-loss units;
- zero source-master leakage and zero silent impossible-outcome clipping;
- >= 15% achieved Bayes-risk reduction at equal actual resources versus
  one-step EVSI/entropy baselines on a complementary-measurement cohort.

Numerical thresholds must be paired with confidence intervals and stratum
sample counts before empirical superiority claims. This v0.1 evaluator does
not yet compute confidence intervals; bootstrap/clustered uncertainty
estimation is a follow-up before external qualification.

## Trust boundary

SHA-256 fields are integrity identifiers, not a trust authority. This crate
does not authenticate receipts/manifests, fit a production calibration model,
prove the hypothesis space exhaustive, estimate causal effects, or guarantee
calibration under unseen shift. Those claims require separate provenance,
statistical design and external review.
