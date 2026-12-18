# ORSE-14 follow-on — action-bound sequential EVSI contract v0.1

**Status:** design specification; not implemented by PR #14514.  
**Date:** 17 December 2026  
**Upstream:** [Symthaea #14426](https://github.com/Luminous-Dynamics/symthaea/issues/14426), [ORSE-14 #14429](https://github.com/Luminous-Dynamics/symthaea/issues/14429), [Mycelix #6917](https://github.com/Luminous-Dynamics/mycelix/issues/6917), [decision-predictability evaluator](https://github.com/Luminous-Dynamics/symthaea/tree/research/orse14-coupling-oracle-2026-12-16/research/decision-predictability-benchmark)

## 1. The v0.6 boundary

PR #14514 supplies a finite table for:

\[
P(y_t\mid h, c_t, \mathcal H_t),
\]

where \(c_t\) is a channel identifier and \(\mathcal H_t\) is the exact ordered observation prefix.

This is deliberately not yet the full measurement-action contract. Two distinct actions may use the same channel with different settings, support windows, reference paths, or calibration state. Conversely, two differently named channels may be copies or derived views of the same underlying source. A channel name cannot stand in for action identity or statistical independence.

Do not route this primitive into the production planner until the following action and lineage binding is implemented.

## 2. Typed action and observation receipts

The future evaluator-facing types should be equivalent to the following conceptual contract. Exact Rust names may change after interface audit.

### Measurement action

- stable `action_id`;
- action implementation/version digest;
- canonical configuration digest and result-schema digest;
- channel / modality identifier;
- input artifact IDs, materialized support/windows and ordered parent evidence IDs;
- measurement-model / conditional-likelihood digest;
- calibration receipt digest, scope and validity interval;
- declared acquisition cost, resource vector, expected latency and deadline;
- permission/authority receipt reference (verified by the authority layer, never by the likelihood model).

### Observation result

- action receipt ID / digest;
- channel and outcome IDs;
- exact source / output artifact digest;
- event time, capture/measurement time, arrival time and decision time as distinct fields;
- calibration state at measurement time and at decision time;
- evidence-lineage digest and verification state;
- result-schema and parser digest.

Personal annotator or operator identity does not belong in the public evidence graph. Identity/rights authority remains in Mycelix's separate authority layer.

### Conditional likelihood row

A row is keyed by:

\[
(\text{action ID},\text{configuration digest},\text{measurement-model digest},
\text{calibration scope},\text{exact history key}).
\]

Its outcome law is:

\[
P(y_t\mid h,a_t,\mathcal H_t,\nu_t),
\]

where \(\nu_t\) is the declared nuisance/dependence state or model context. The current v0.6 module does not yet encode all these key fields.

The history key must be canonical, ordered and content-addressed. It includes the relevant preceding action-result receipts, not only display labels or channel names. A digest provides integrity and stable addressing; it does not establish that two sources are statistically independent.

## 3. Posterior and EVSI must share one outcome model

For each candidate action \(a\), use the same frozen conditional outcome law in both inference and acquisition:

\[
P(h\mid\mathcal H_t,y,a)
\propto P(y\mid h,a,\mathcal H_t)P(h\mid\mathcal H_t).
\]

For a declared downstream loss \(L\), define the current decision risk:

\[
R(\mathcal H_t)=\min_{d\in\mathcal D_{\rm allowed}}
\mathbb E[L(d,h)\mid\mathcal H_t].
\]

Then:

\[
EVSI(a\mid\mathcal H_t)=R(\mathcal H_t)-
\sum_y P(y\mid a,\mathcal H_t)
R(\mathcal H_t,y,a).
\]

The outcome marginal \(P(y\mid a,\mathcal H_t)\) must be induced by the same state-conditional likelihood model and the current posterior. Do not calculate posterior updates from a conditional law but calculate EVSI from an unrelated marginal model. Do not use raw entropy reduction as a substitute for downstream decision improvement.

Cost, latency, information, intervention risk and decision loss remain separate outputs. The system returns a Pareto/admissibility report rather than hiding them inside one unexplained scalar.

## 4. Model ambiguity and robust action choice

A single normalized likelihood model can still be wrong. Let \(\mathcal M\) be a declared set of admissible models / dependence structures. A robust sequential policy can be evaluated as:

\[
\min_{a\in\mathcal A_{\rm safe},\,\pi}
\sup_{M\in\mathcal M}
\mathbb E_M[L(\pi(\mathcal H_t,Y_a),h)\mid\mathcal H_t],
\]

subject to hard constraints such as:

\[
\text{authorization}(a)=\text{valid},\quad
\text{critical risk}(a)\le\epsilon,\quad
\text{cost}(a)\le B,\quad
\text{latency}(a)\le D.
\]

A model-wise lower bound on value of information can also be reported:

\[
\underline{EVSI}(a\mid\mathcal H_t)
=\inf_{M\in\mathcal M}EVSI_M(a\mid\mathcal H_t).
\]

Do not assume that this lower bound is automatically an optimal policy objective; compare it with minimax downstream loss and regret under the declared decision contract.

This composes naturally with the finite coupling oracle in PR #14448 when only marginals or bounded likelihoods are known and cross-source dependence remains unidentified. If the allowed model set cannot support a reliable action ranking, return UNKNOWN / ABSTAIN. Do not fill the gap by multiplying source marginals.

This follows the decision-focused direction of:
- [R-IDeA (AISTATS 2026)](https://proceedings.mlr.press/v300/tang26d.html): representativeness, informativeness and error de-amplification under misspecification;
- [ARED (arXiv:2612.11038, 7 Dec 2026)](https://arxiv.org/abs/2612.11038): robust experimental design targeting actions rather than uncertainty.

These are comparator methods and related work, not components implemented in v0.6.

## 5. Hard state transitions

Recommended action lifecycle:

1. PROPOSED — candidate requests an action from the visible catalogue.
2. AUTHORIZED — Mycelix / authority layer validates permission and scope.
3. ADMITTED — platform checks safety constraints, budget, latency and deadline.
4. EXECUTED — action executor records implementation/configuration receipt.
5. OBSERVED — result is attached with exact timing, source and calibration metadata.
6. VERIFIED — evidence authority validates receipt integrity, validity and lineage.
7. UPDATED — evaluator applies the action-bound conditional likelihood.
8. REPLAYABLE — independent replay resolves the exact model, action, history and result digests.

The cognition/model layer cannot self-authorize. The evaluator's hidden states, likelihoods, losses and posterior are not returned to the candidate. An action request is not itself new evidence about the hidden world. A future arrival or revoked calibration must not be silently backdated into a prior decision.

## 6. Required negative and positive controls

- same source bytes analyzed twice under different feature names;
- deterministic copy / separator / embedding descendants;
- shared calibration nuisance with independently named instruments;
- overlapping source windows and multi-resolution transforms;
- a genuinely independent complementary measurement (must retain incremental value);
- same channel, different action parameters/configuration digest;
- different channel IDs, same upstream artifact or model;
- stale/revoked calibration, including revocation learned after the measurement;
- event-time / arrival-time inversion and late evidence;
- unknown lineage (must be UNKNOWN, not INDEPENDENT);
- model drift / OOD and an unmodeled mechanism;
- unauthorized / unsafe / over-budget action (must be rejected regardless of information gain);
- no positive decision value after cost (abstention is correct).

## 7. Acceptance gates before planner integration

1. Exact conditional posteriors and EVSI match a brute-force joint oracle on finite state/action/outcome spaces to absolute error ≤ 1e-10.
2. Duplicate evidence adds zero incremental log-likelihood on exact fixtures; shared-noise results match the joint oracle.
3. Independent-complementary controls retain their expected incremental value.
4. Action/configuration substitution and history-order substitution are rejected or select a distinct explicitly modeled row.
5. Unknown / stale / revoked / out-of-support action models fail closed.
6. The action selector never violates authority, safety, budget or deadline gates in frozen negatives.
7. Risk/regret/cost/latency/calibration are reported separately.
8. Model/harness/data/tool digests and every trial are independently replayable.
9. No SOTA, causal, physical-reliability or consciousness claim is inferred from passing this software contract.

## 8. Implementation sequencing

- Keep v0.6 table and five-case JSONL corpus as the bounded reference.
- Add action-bound types in a separate module; do not change legacy `ObservedSignal` silently.
- Add a conditional sequential-EVSI adapter using those types and existing decision losses.
- Reuse Mycelix #6917 for evidence lineage; do not create a parallel provenance graph.
- Use PR #14448's robust coupling oracle for small unknown-dependence sets and compare with ARED/R-IDeA-style methods.
- Only then connect to SDCB v2 and real measurement workflows with held-out device/site/time splits.

**Claim boundary:** this document specifies the next engineering contract. No action-bound sequential EVSI integration is claimed to exist in PR #14514.
