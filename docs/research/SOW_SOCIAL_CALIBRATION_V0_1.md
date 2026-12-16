# SOW v0.6 — Scoped Social Prediction Calibration

**Status:** Additive implementation proposal in draft PR.  
**Base:** main at aeca088ea69ec4daf3fe372ba275c09cbcc33d89.  
**Scope:** Outcome-verified calibration for forecasts made by identified peer agents.

## Motivation

The current SocialCoherence implementation stores a MentalModel confidence value that increases by a fixed amount with every observation. That quantity is not calibrated against forecast outcomes. predict_response() then combines this heuristic confidence with relationship trust. These concepts should not be conflated:

- familiarity / number of observations;
- predictive performance in a declared domain;
- relationship trust and interaction history;
- identity authenticity;
- evidence independence;
- permission and authority.

This change introduces a separate calibration registry. It does not replace the existing social model, change the legacy should_cooperate() contract, decide whether an agent is trustworthy in general, or grant authority.

## API

SocialPredictionCalibration records a probability forecast and its later binary outcome under:

- agent identity;
- exact, versioned evaluation scope;
- unique evaluation-unit ID.

It computes rolling Brier score and equal-width-bin expected calibration error (ECE). Repeated submission of the same evaluation-unit ID is rejected, including after the observation has left the rolling metrics window. Scopes are isolated by agent and scope key.

The default policy is explicit and configurable:

- at least 30 observations;
- 10 equal-width calibration bins;
- rolling window of 256 outcomes;
- Brier score no greater than 0.20;
- ECE no greater than 0.10.

These are research defaults, not validated universal thresholds.

## Safety and interpretation boundaries

A MeetsPolicy assessment means only that recent, scoped forecasts satisfy the chosen predictive-calibration criteria. It does not establish:

- truth of any particular claim;
- honesty or benevolence;
- independence of evidence;
- identity authenticity;
- broad reputation or trustworthiness;
- consent, authority, or authorization;
- suitability for high-impact cooperation.

A scope must change when the task distribution, measurement process, model/tool profile, or outcome definition materially changes. Do not pool calibration across unrelated domains.

This module does not perform evidence lineage or remote report admission. It composes with the existing issue #639 and symthaea-epistemic-types / evidence-plane work rather than duplicating them.

## Integration

SocialCoherence owns the registry and exposes additive methods:

- record_peer_forecast_outcome
- peer_forecast_calibration
- peer_forecast_assessment

No existing method's behavior changes. In particular, should_cooperate() remains a legacy relationship heuristic for compatibility and must not be treated as a permission check.

## Validation

The module contains deterministic unit tests for:

1. no-data and insufficient-data states;
2. calibrated and confidently wrong forecasts;
3. duplicate evaluation-unit rejection;
4. invalid probability rejection;
5. agent/scope isolation;
6. rolling-window calibration collapse;
7. duplicate rejection after window eviction;
8. invalid policy and identifier rejection.

Repository CI must validate the exact PR head with Rust 1.96.0 formatting, tests, and strict Clippy. No pass is claimed before those checks complete.


## Research positioning and benchmark plan

This work should be evaluated alongside, not in place of, current social-agent baselines:

- Cooperation Bench (December 2026): https://arxiv.org/abs/2612.15271 — tests workplace cooperation such as asking the right colleague, waiting for a decision owner, and informing affected people. The SOW module contributes scoped forecast calibration, not a replacement for the benchmark.
- Collaborative Intelligence benchmark: https://zou-group.github.io/collaborative-intelligence/ — broad teamwork evaluation across eight dimensions. Use as an external outcome benchmark.
- AgentWorld: https://agentworld.io/leaderboard — long-horizon multi-agent collaboration, including 3–20 agents and repeated rounds.
- PNAS Nexus evidence-sharing experiment (12 December 2026): https://doi.org/10.1093/pnasnexus/pgag440 — in one five-agent setting, evidence-sharing prompts improved group accuracy for GPT-4.1-mini; Claude Sonnet 4.6 reached ceiling performance in both conditions. This supports evidence-first communication but does not validate this calibration module.
- Evidence-grounded diagnosis of collective mechanisms: https://arxiv.org/abs/2609.38761 — argues that correct final answers do not prove that collective mechanisms operated correctly; diagnostics need execution records and intervention/replay evidence.

### Required SOW comparisons

Run identical frozen agent tasks with the same model, tools, prompts, context, compute and agent count under:

1. Existing SocialCoherence heuristic confidence.
2. Outcome-calibrated peer forecasts only.
3. Evidence-first capsules with source lineage (using the existing epistemic/evidence infrastructure).
4. Full SOW combination: scoped calibration, evidence-first exchange, provenance/dependence checks and explicit authorization.

Report Brier score, log loss, ECE with uncertainty intervals, selective risk/coverage, false confidence under distribution shift, calibration recovery after drift, task success, query/communication cost, privacy violations, unsupported consensus and decision audit completeness. Do not collapse these into one score.

### Design limitations

- ECE is binning-sensitive and sample-size-sensitive. Report Brier/log loss and reliability diagrams as well; pre-register bins and confidence intervals.
- Rolling windows detect recent collapse but can be noisy. Compare fixed, rolling and change-point-triggered calibration in later experiments.
- Duplicate evaluation IDs prevent repeated scoring of the same local unit. They do not prove cross-agent evidence independence; that remains a separate provenance/dependence problem covered by the existing multi-agent evidence work.
- Agent IDs passed to this API are not cryptographically authenticated by this module. The caller must bind identity through the existing authenticated transport/identity layer.
- Calibration of a peer's forecast is not calibration of Symthaea's own ToM prediction about that peer. Keep those forecast directions distinct in future APIs and metrics.
