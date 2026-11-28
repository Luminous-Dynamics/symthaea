# Decision-Relevant Predictability Benchmark

**Status:** executable finite-world Bayesian and prior-free robust decision-value evaluator; broader chaotic-systems benchmark remains a protocol proposal.

Parent research protocol: [issue #12546](https://github.com/Luminous-Dynamics/symthaea/issues/12546).

Standalone Rust workspace: this directory. It has no external crate dependencies and uses a pinned Cargo.lock.

## Research question

Can a model preserve decision quality, calibrated uncertainty and useful dynamical information beyond the horizon at which exact pointwise trajectory prediction becomes unreliable, while spending fewer sensing and compute resources than fixed-cadence or prediction-only policies?

Pointwise forecast accuracy, autonomous dynamical fidelity, decision utility, epistemic reliability and full resource cost are distinct evaluation axes. There should be no unqualified composite score.

## Implemented finite-world evaluator

The current Rust library provides:

- Candidate-visible episode, observation, permitted-probe and submission types.
- Separate evaluator-side hidden state priors, decision-loss tables and evidence/probe outcome likelihoods.
- Explicit conditional-independence declaration for multiple evidence channels. Correlated observations require one joint channel; the evaluator does not silently multiply arbitrary marginal likelihoods.
- Posterior updating from authorized evidence.
- Information-set Bayes risk under a frozen worst-case decision-loss constraint.
- A separately labelled perfect-information lower bound and irreducible information gap.
- Candidate expected loss, worst-case risk-gate result and decision regret.
- Exact finite-outcome expected value of sample information (EVSI), acquisition cost, net EVSI and mutual information in bits.
- Probe permission, componentwise budget admission and decision-deadline checks.
- A separate prior-free robust mode in `src/robust.rs`: set-valued outcome supports, worst-case minimax decision loss before/after an observation, and guaranteed worst-case decision-loss reduction without priors or likelihood magnitudes.
- Permission, declared cost-budget and decision-deadline checks for the robust mode; acquisition cost remains separate from task loss and is never silently scalarized.
- A typed covariance-to-robust adapter, `evaluate_covariance_guided_robust_probe`, which retains the Stage-B experiment/method IDs, D² diagnostic and covariance-matrix digest alongside the Stage-A robust result. It never turns D² into a probability, likelihood, support set or decision value.
- Fail-closed validation of prior mass, outcome likelihood normalization, missing decision losses, unknown observations/probes and mismatched public probe contracts.

The current known-answer tests include:
- observationally equivalent passive evidence and irreducible decision risk;
- a perfectly discriminating probe with positive net decision value;
- a one-bit diagnostic with zero downstream decision value;
- a frozen worst-case risk veto;
- over-budget and late probe rejection;
- unknown/unpermitted probe rejection;
- malformed outcome likelihood mass;
- rejection of multiple evidence channels when conditional independence is not declared.

The evaluator is deterministic and does not simulate probe execution. It computes the value of a requested probe from the evaluator's declared likelihood model. The posterior and risk reports are evaluator outputs and must not be returned to the candidate during a confirmatory episode.

## Experimental sequential robust policy oracle

The new `src/sequential.rs` module adds a finite-horizon, prior-free policy-tree reference with:

- Set-valued observation supports, including overlapping outcomes.
- Branch-specific continuations driven by public protocol state; action outcome supports are validated as exhaustive over the states reachable at that protocol node, not over unrelated branches of the global state universe.
- Component-wise integer resource budgets and explicit result deadlines.
- A bounded backward dynamic programme and a separately written exhaustive policy-tree enumerator.
- Explicit terminal decisions; separate current-state minimax/risk-gate fields from the selected policy's terminal loss/risk-gate fields; evaluator-only per-terminal receipts bind action/outcome supports, terminal decision/loss and branch-specific resource vectors; no implicit abstain action or execution authorization.
- A 16-state non-myopic branch-unlock fixture and formal policy contract in [PR #13569](https://github.com/Luminous-Dynamics/symthaea/pull/13569). The Rust implementation is tracked in [PR #13571](https://github.com/Luminous-Dynamics/symthaea/pull/13571).

**Qualification status: uncompiled / untested.** Fourteen Rust test functions have been authored, including dynamic-programme versus exhaustive-enumerator comparison (including 96 deterministic generated tiny worlds), current-versus-planned risk-gate separation, sub-tolerance policy-improvement preservation, lexicographic decision tie-break determinism, exact terminal resource-path accounting with compatible-state supports, terminal decisions/losses and branch-dependent compute costs, nuisance dead-end handling, overlapping supports, deadline rejection (including a delayed follow-up), cumulative sequence-cost enforcement, component-wise budget enforcement, incomplete-support rejection and action-permission enforcement. No Rust formatter, compiler, test runner or strict Clippy result has yet been obtained for this module. Do not use it as a qualified evaluator until exact-head Rust 1.96 formatting, compilation, tests and strict Clippy pass.

This module is a tiny-world reference oracle, not the production research policy, a general scheduler, a Bayesian EVSI implementation, or an experiment execution authority. It shares only the declared model semantics; the exhaustive enumerator separately constructs the full contingent policy-tree choice set rather than calling the dynamic-programming recurrence.

## Decision-Sufficient Experiment Cost (DSEC) frontier

The new `src/dsec.rs` module adds a prior-free, finite-support cost frontier over the existing sequential-policy enumerator:

- Exact sufficiency requires the selected terminal decision to be optimal in every evaluator-compatible state on every reachable branch.
- Epsilon sufficiency bounds the maximum per-state terminal regret at every leaf; the epsilon is declared by the task.
- Every terminal decision alternative is retained by the exhaustive enumerator. This matters when the minimax tie-break selects a decision that is not the common optimal action, even though another equal-minimax terminal decision is optimal across the whole support.
- DSEC uses the existing dynamic programme and the independent exhaustive enumerator, checks their best worst-case terminal loss agrees, then evaluates the exhaustive policy set for decision sufficiency.
- The resulting frontier keeps component-wise non-dominated worst-case resource vectors and exact terminal-path receipts. It never converts time, energy, experiment units or compute into a synthetic scalar.
- An empty frontier is explicitly infeasible. Zero-cost stop policies remain on the frontier when the current information is already decision-sufficient.
- The frontier is evaluator-only; complete policy trees and support sets are not candidate-visible and do not authorize physical interventions.

Seven DSEC Rust tests are authored for zero-probe action equivalence, decision-sensitive intervention, terminal-decision tie preservation, exact versus epsilon stopping, incomparable resource vectors, and explicit infeasibility. These tests and the changed sequential enumerator are not yet executed. The DSEC enumerator is bounded by the existing exhaustive-policy work cap and can grow exponentially; it is a tiny-world reference, not a scalable general planner.

The metric is named DSEC for this benchmark proposal; the research claim is not that decision-aware experimental design is new. The intended contribution is an executable finite-support, state-changing-intervention frontier with independently enumerated policy alternatives and component-wise worst-case resource costs.

## Run

~~~bash
cargo fmt --manifest-path research/decision-predictability-benchmark/Cargo.toml -- --check
cargo test --manifest-path research/decision-predictability-benchmark/Cargo.toml --locked --all-targets
cargo clippy --manifest-path research/decision-predictability-benchmark/Cargo.toml --locked --all-targets -- -D warnings
~~~

Focused workflow: [Decision-Relevant Predictability Evaluator](https://github.com/Luminous-Dynamics/symthaea/actions/workflows/decision-predictability-benchmark.yml).

A passing run qualifies only this small finite-world evaluator. It does not qualify the full #12546 benchmark, chaotic-system reference generators, external baselines or physical sensor measurements.

Focused exact-head qualification: [workflow run 45383264646](https://github.com/Luminous-Dynamics/symthaea/actions/runs/45383264646), commit d66d216d77d7b9d70cbbd7e66fa75a4bda3f6738. Rust 1.96.0 formatting, **16 tests (16 passed, 0 failed)** and strict Clippy all passed. This qualifies the finite-world Bayesian and robust decision-value primitives plus the typed covariance-to-robust adapter only; it is not the full #12546 benchmark.

## Decision-value modes and covariance integration

Use the Bayesian evaluator only when prior probabilities and outcome likelihoods are justified. Use the robust evaluator when the defensible information is a set of possible states/outcomes and no probability model is warranted. Keep their outputs in separate fields and separate benchmark tables.

The covariance-aware Stage-B planner (Symthaea PR #13453) supplies prior-free worst-case hypothesis-separation scores. Those distances can help rank experiments for discrimination, but they do not by themselves define observation outcome supports, calibrated likelihoods, or decision losses. A typed adapter must bind the actual experiment response model and downstream decision policy before any Stage-B score can feed the robust decision-value evaluator. Never relabel Mahalanobis separation as EVSI or EIG.

## Existing related implementations — separate owners

- [#9817](https://github.com/Luminous-Dynamics/symthaea/issues/9817) owns the active-sensing / decision-focused value-of-information task contract.
- [PR #9821](https://github.com/Luminous-Dynamics/symthaea/pull/9821) contains a separate Rust active-sensing planner under research/temporal-bench. It estimates expected task-loss reduction, rejects high-entropy but decision-irrelevant observations, checks six sensor-specific resource dimensions, and returns a Pareto frontier with provenance-bound receipts. It is not the paired-world evaluator described here.
- [#12407](https://github.com/Luminous-Dynamics/symthaea/issues/12407) owns observation time/mask/modality/event semantics.
- [#12502](https://github.com/Luminous-Dynamics/symthaea/issues/12502), [#12505](https://github.com/Luminous-Dynamics/symthaea/issues/12505), [#12506](https://github.com/Luminous-Dynamics/symthaea/issues/12506) and [#12624](https://github.com/Luminous-Dynamics/symthaea/issues/12624) own known-truth dynamics, Lyapunov qualification and predictor comparisons.
- [#5476](https://github.com/Luminous-Dynamics/symthaea/issues/5476), [#5477](https://github.com/Luminous-Dynamics/symthaea/issues/5477) and [#5478](https://github.com/Luminous-Dynamics/symthaea/issues/5478) own internal value-of-computation calibration, bounded enforcement and causal metareasoning ablations.

Do not create a competing scheduler or claim that PR #9821 supplies the paired-world evaluator, chaotic reference generators, or independent evaluator process.

## Evaluator security boundary

The candidate-visible and evaluator-side types make the interface explicit, but a Rust type boundary in one process is **not** a process-security boundary. Confirmatory runs must keep evaluator truth, priors, hidden likelihoods and loss tables in a separately permissioned process/environment and release only authorized observations to candidates.

Recorded high-rate traces can support an emulated acquisition model at requested timestamps; interpolation must not be presented as an actual observation. Physical energy claims require policy-controlled measurements on target hardware, including acquisition, wake, conversion, compute, storage and transmission.

## Remaining implementation gates

Before this becomes the complete #12546 benchmark:
1. add deterministic paired-world generation with evaluator-only truth and an independently permissioned execution boundary;
2. add multiple observation channels with joint likelihood models for correlated modalities;
3. add noisy, missing, delayed, duplicated and stale probe/observation controls;
4. add reference generators and qualified Lyapunov normalization for the planned dynamical systems;
5. add persistence, linear AR, ESN, NGRC, NGRC-MDS and eligible neural baselines under matched training/compute budgets;
6. implement the complete active-observation policy tournament and Pareto resource accounting;
7. publish paired confidence intervals, worst-regime results and full failure denominators.

Resource dimensions are comparable only when units, measurement boundaries, hardware and workloads match. This crate does not measure physical energy or hardware performance. Expected information gain about hidden state is reported separately from EVSI; a probe can reduce entropy without changing the optimal decision. The prior-free robust module is a different estimand again: it reports a guaranteed worst-case loss reduction over declared outcome-support sets, not an expectation.

No output from this crate establishes SOTA, physical reliability, causal reconstruction or consciousness.
