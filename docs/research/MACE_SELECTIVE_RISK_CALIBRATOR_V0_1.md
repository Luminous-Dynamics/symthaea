# MACE selective evidence risk calibrator v0.1

<badge label="Dedicated checks passed" color="success"/> Standalone Rust 2024 crate; 16 tests, strict Clippy and schema parsing pass on the exact PR head. This does not constitute full workspace CI, external benchmark performance, or production certification.

## Primary endpoint

The primary endpoint is the probability that a new independent calibration cluster contains at least one accepted decision whose evaluator-only bounded loss exceeds a preregistered unacceptable-loss threshold. Each cluster contributes one Bernoulli observation at a given group and threshold: it is selected when at least one eligible case passes the sufficiency threshold, and unsafe when any selected case exceeds the loss limit. Repeated turns, assertions, evidence spans and ablation rows do not inflate the number of independent trials.

This is deliberately stricter than a row-level endpoint. Mean selective loss is descriptive; this version does not claim a separate per-row risk guarantee.

## Exact finite-sample bound and threshold selection

For k unsafe clusters among n selected clusters, the one-sided Clopper-Pearson upper bound solves `P_p(X ≤ k) = δ_adjusted` for `X ~ Binomial(n, p)`. The bound is exact for the declared independent-cluster Bernoulli endpoint, conditional on the sampling/exchangeability design.

Two preregistered threshold-selection modes are available:

1. **FixedSequenceCluster (default).** Thresholds are frozen in descending sufficiency-score order (strictest to most permissive), before calibration labels are examined. For each declared group, the method tests the nested acceptance prefixes in that fixed order and stops at the first threshold whose exact upper bound exceeds the target or whose accepted cluster support falls below the floor. Family-wise delta is allocated across groups; no additional threshold-count division is used because the fixed-sequence procedure does not proceed beyond a failed hypothesis. This follows the fixed-sequence confidence-interval calibration pattern in Dong, Hao and Shinnou, *Stats* 2026, DOI [10.3390/stats9050109](https://doi.org/10.3390/stats9050109). MACE's adaptation changes the Bernoulli unit to an independent cluster containing any unsafe accepted case; that adaptation remains conditional on the stated cluster design and merits independent statistical review.

2. **BonferroniSimultaneous.** Applies correction across every declared group × threshold hypothesis. It is more conservative but can identify later safe regions after an earlier threshold fails, which is useful when the risk curve is non-monotone.

With zero unsafe clusters, an unadjusted 95% upper bound is about 9.5% at 30 independent selected clusters and falls below 5% only at 59. The fixed-sequence method still divides delta across groups; simultaneous Bonferroni divides it across groups and thresholds. The configurable 30-cluster floor is a minimum-support gate, not a promise that a 5% risk target is certifiable.

## Hierarchical groups and fallback

Groups form an explicit parent tree. A parent's calibration pool includes rows assigned to that group or its descendants. A leaf may fall back only when its own support is insufficient, fallback is explicitly enabled, and the declared parent has a usable integrity-checked certificate. The leaf certificate records the parent group and exact parent certificate digest. Fallback is not used to conceal demonstrated risk exceedance or distribution shift.

## Decision-time contract

At decision time, the controller requires the current decision policy digest, sufficiency-score-definition digest, group-hierarchy digest and group identifier to match the certificate. A mismatch abstains and suppresses the risk bound. The certificate's integrity commitment is recomputed before it can be used.

Decision actions are kept explicit: accept-and-act, retrieve more, acquire evidence, abstain or escalate. Deterministic evidence, authority, scope, lineage and lifecycle gates dominate every statistical score.

## Coverage semantics

`coverage` is the probability that an independent cluster contains at least one accepted case. `decision_coverage` is the equal-cluster-weighted fraction of individual decisions accepted. They are different metrics and must not be interchanged: many rows from one cluster do not create additional independent risk trials.

## Guarantee assumptions and limits

- Calibration and evaluation splits are disjoint at the true independent cluster boundary.
- Cluster-level unsafe indicators are independent and identically distributed, or a defensible sampling design justifies the binomial bound.
- The score, loss, decision policy, thresholds, group tree and hard-gate definitions are frozen and hashed.
- Candidate code cannot observe evaluator-only losses, outcomes or calibration labels.
- The declared multiplicity family covers only the preregistered groups and thresholds; post-hoc groups are not covered.
- Detected distribution shift suspends certification. This kernel does not prove exchangeability or detect every form of shift.
- SHA-256 commitments provide integrity, not issuer identity, signatures or independent evaluator custody.

No guarantee transfers automatically to a new policy, score, hierarchy, source distribution, language, model revision or deployment population. Retrieval similarity, HDC similarity, LLM confidence and bootstrap intervals are not substitutes for the stated exact bound.

## Synthetic validation

Sixteen deterministic Rust tests cover the zero-violation exact bound and sample-size consequence, fixed-sequence ordering and stopping, simultaneous multiplicity correction, safe threshold selection, hard-gate precedence, risk-exceeds-target status, explicit parent fallback, shift and exchangeability suspension, hierarchy/digest rejection, retrieve-more behavior, certificate-gated acceptance, policy/score/hierarchy invalidation, separate cluster/decision coverage, and tamper rejection.

Exact-head validation: [workflow run #51](https://github.com/Luminous-Dynamics/symthaea/actions/runs/46064133946).

## Run

```bash
cargo test --manifest-path research/mace-selective-risk-calibrator-v0-1/Cargo.toml
cargo clippy --manifest-path research/mace-selective-risk-calibrator-v0-1/Cargo.toml --all-targets -- -D warnings
```

This is an offline calibration kernel, not a production policy or external guarantee. Have the estimator and sampling assumptions independently reviewed before describing any deployment as calibrated or certified.