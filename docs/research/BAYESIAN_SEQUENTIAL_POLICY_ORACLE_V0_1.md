# Bayesian Sequential Policy Oracle v0.1

**Status:** experimental evaluator-side reference implementation; exact-head Rust qualification pending.

Parent: [#13567 — exact sequential policy oracle for adaptive scientific experiments](https://github.com/Luminous-Dynamics/symthaea/issues/13567).

Implementation: stacked follow-up to [PR #13571 — prior-free sequential policy oracle](https://github.com/Luminous-Dynamics/symthaea/pull/13571).

## Why a separate Bayesian oracle?

The existing `src/sequential.rs` oracle is prior-free. It reasons over set-valued outcome supports and minimizes worst-case terminal loss. It deliberately assigns no probabilities.

The existing one-step Bayesian evaluator computes posterior Bayes risk and one-step EVSI from a supplied prior and likelihood model. It does not solve a complete adaptive policy tree.

This module fills the finite-horizon Bayesian step explicitly requested by #13567. It does not replace either existing evaluator:

- **Prior-free robust:** use when possible states/outcomes are known but defensible prior probabilities or likelihood magnitudes are not.
- **Bayesian sequential:** use only when the finite prior and each action's outcome likelihoods are defensible for the declared scope.
- **One-step Bayesian:** retain as a transparent comparator and simpler reference.

These are different estimands and must remain separately reported.

The per-action likelihood contract is conditional on the **complete declared hidden state**. Shared latent noise, instrument calibration drift or correlated measurement errors must be represented in that state or in a richer joint observation model. Do not multiply marginal likelihoods for correlated measurements while omitting their shared cause; that would double-count evidence and produce overconfident posteriors.


## Mathematical contract

Let hidden state be \\(S \\in \\mathcal{S}\\), terminal decision \\(d \\in \\mathcal{D}\\), and caller-supplied task loss \\(L(d,s) \\in [0,1]\\). The prior is \\(p_0(s)\\). Each legal action \\(a\\) has cost vector \\(c_a \\in \\mathbb{N}^m\\), result delay \\(\\tau_a\\), outcomes \\(o \\in \\mathcal{O}_a\\), likelihood \\(P(o \\mid s,a)\\), and a public next-protocol state.

At any public history with posterior (p), protocol state (q), remaining resource vector (b), current step (t), and remaining horizon (h), the stop value is the minimum terminal Bayes risk:

\[
R(p)=\min_{d\in\mathcal D}\sum_{s\in\mathcal S}p(s)L(d,s).
\]

For action (a), the outcome probability and posterior are:

\[
P(o\mid p,a)=\sum_s p(s)P(o\mid s,a),
\qquad
p(s\mid o,a)=\frac{p(s)P(o\mid s,a)}{P(o\mid p,a)}.
\]

The finite-horizon recurrence is:

\[
V(p,q,b,t,h)=\min\left\{
R(p),
\min_{a\in A(q,b,t,h)}
\sum_{o:P(o\mid p,a)>0}
P(o\mid p,a)
V(p(\cdot\mid o,a),q_{a,o},b-c_a,t+\tau_a,h-1)
\right\}.
\]

(A(q,b,t,h)) contains only caller-declared actions legal in public protocol state (q), component-wise within the remaining resource budget, and returning before the deadline. Stopping is always an explicit terminal choice; no implicit abstention, fallback or action authorization is introduced.

The root no-acquisition Bayes risk is (R(p_0)). Gross EVSI is:

\[
\operatorname{EVSI}_{\mathrm{gross}}=R(p_0)-V(p_0,q_0,b_0,t_0,h_0).
\]

Experiment costs are **not** silently subtracted from task loss. They remain in the resource vector and expected resource receipt. An application may define a separate utility conversion only if the application owns and documents that value judgment.

## Implementation boundary

The Rust reference is in `research/decision-predictability-benchmark/src/bayesian_sequential.rs`.

It currently provides:
- finite state/decision/protocol/action/outcome contracts;
- normalized priors and normalized per-state outcome likelihoods;
- posterior updates from public outcomes;
- branch-specific continuations;
- component-wise integer resource budgets and deadline checks;
- bounded horizon and search-node/path caps;
- deterministic action/outcome/decision ordering;
- full terminal-path probability, terminal posterior/decision/loss and resource-vector receipts;
- no-acquisition Bayes risk, expected terminal loss and gross EVSI as separate values.

The prior-free robust evaluator remains in `src/sequential.rs`; the one-step Bayesian evaluator remains in `src/lib.rs`. No generic scheduler, runtime or posterior service is introduced.

## Known-answer fixtures and current tests

The current module tests:
1. A noisy one-step diagnostic: prior risk 0.50, expected posterior terminal loss 0.15 and gross EVSI 0.35.
2. A two-stage branch-unlock world: B selects the legal C0/C1 continuation; four equally likely terminal states are identified; terminal risk 0, gross EVSI 0.75, expected experiment use 2 and expected compute use 0.5.
3. A high-entropy but decision-irrelevant nuisance measurement that must not be selected.
4. Invalid prior and likelihood normalization.
5. Resource/deadline limits, including a useful first observation whose follow-up is too late.
6. Deterministic terminal-decision tie-breaking.
7. An independently written exhaustive one-step policy enumeration that cross-checks the dynamic-programming value on the noisy diagnostic fixture.

The two-stage branch-unlock case is a hand-enumerated known answer. A separate exhaustive multi-step policy-tree enumerator and generated-world DP cross-check are not yet implemented for the Bayesian module; do not imply they are.

## Benchmark plan

Compare on matched finite worlds and identical public observations, allowed actions, task losses, deadlines and resource vectors:

1. Stop immediately / no acquisition.
2. Random legal policy.
3. Best one-step EVSI.
4. Greedy EIG (diagnostic only; not a decision-value objective).
5. Fixed action sequence.
6. Bayesian sequential dynamic programme (evaluator-only exact oracle).
7. Prior-free robust sequential oracle on worlds where only outcome support is defensible.

Report separately:
- expected terminal loss and gross EVSI;
- realized regret against evaluator truth when a known-truth simulation is used;
- experiment/compute/time/energy resource vectors and expected path usage;
- policy depth, branch coverage, impossible-outcome handling and invalid-action rate;
- calibration and likelihood-misspecification sensitivity;
- prior-shift and outcome-channel shift performance;
- worst-scenario and CVaR regret from separately declared robust analyses;
- failure, no-action, timeout and unresolved denominators.

The exact Bayesian oracle is an evaluator-side upper reference, not a candidate policy and not a deployable scheduler.

## Research hypotheses

- **H1 — non-myopic value:** on branch-unlock worlds, the exact sequential policy has lower expected terminal loss than every admissible one-step or fixed-batch comparator under the same resource vector.
- **H2 — nuisance rejection:** the policy stops rather than acquiring measurements that reduce entropy but cannot change the terminal decision.
- **H3 — adaptation:** branch-specific continuation improves expected decision quality only when outcome-conditioned follow-ups are genuinely useful; it is not assumed to win on every domain.
- **H4 — model sensitivity:** calibration or prior misspecification can reverse the policy ranking; a finite Bayesian optimum is not an open-world robustness guarantee.

These are hypotheses to test, not established performance claims.

## SOTA and industry context

Skill acquisition and sequential decision quality are different benchmark dimensions.

- CASCADE / SciSkillBench reports 94.5% on its 116-task materials-science and chemistry suite with GPT-5, compared with 85.3% for Codex using the same backbone; memory transfer is also reported across model backbones. This is strong evidence for measuring cumulative executable skill acquisition, but not a comparison of sequential-policy optimality. [Nature Machine Intelligence, 16 December 2026](https://www.nature.com/articles/s42256-026-01350-5).
- DeltaScience v1.0 reports a leading score of 61.3 on its 65 private tasks; its leading configuration has pass@5 60.0% versus pass^5 49.2%, with 61.1% of task/configuration cells never passing. Repeated reliability and unsolved-task coverage therefore matter independently of best-of-k success. [arXiv:2611.35868](https://arxiv.org/abs/2611.35868).
- Autonomous Science Bench v0.1 contains six campaigns with separate discovery and held-out learning gates. Its December 17 live leaderboard lists 72.2% for GPT-6 Astra(max)/Codex and 66.7% for Opus 5.5(max)/Claude Code; these are pilot results, not a large stable benchmark. [Official leaderboard](https://asb.open-ssi.org/leaderboard), [campaign definitions](https://asb.open-ssi.org/run).
- Agentic Science Playground reports a gap between clean-room and open-wild performance, shortcut behaviour, verifier-budget effects and a substantial human-assistance delta. [arXiv:2612.10165](https://arxiv.org/abs/2612.10165).

Symthaea should compare against these benchmarks only using their exact task releases, harnesses, model identities, effort and resource budgets. The Bayesian sequential oracle is a complementary decision-policy reference; it is not a substitute for those end-to-end evaluations.

## Qualification gates

Before using this module as a qualified evaluator:
- run Rust 1.96 `cargo fmt --check`, locked tests and strict Clippy on the exact head;
- add an independent exhaustive multi-step policy-tree implementation and generated small-world agreement;
- add likelihood-misspecification, prior-shift, overlapping-support and near-zero-probability controls;
- add full task/manifests/receipt binding through existing CMAQ owners rather than a new receipt system;
- preserve evaluator/candidate process isolation; this module's Rust types are not a security boundary;
- run matched baseline tournaments and report complete resource/failure denominators.

No CI result, scientific discovery, physical experiment, external SOTA result or real-world likelihood calibration is claimed by this protocol.
