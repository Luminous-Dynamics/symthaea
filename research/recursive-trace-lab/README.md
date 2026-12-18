# Recursive Trace Lab (RTL Lab)

**Status: research prototype, v0.1.** This directory begins an isolated Rust research implementation of finite-state first-return trace kernels and the experiments needed to evaluate Recursive Trace Logic (RTL).

The project deliberately separates four things:

1. **Trace mathematics** — finite Markov kernels, observer windows, first-return kernels, and their numerical diagnostics.
2. **Recursive model architecture** — policies that select legal state-space transformations, meta-policies that select policies, and further levels. This is a developing formalization target, not yet a validated general-purpose agent.
3. **Decision optimization** — objectives such as predictive discrepancy, task utility, uncertainty, and computational cost. These are pluggable research choices, not silently assumed to be part of the trace theorem.
4. **Visualization** — an interface over immutable, versioned model snapshots. It must not be the source of mathematical truth.

## Why this is separate from production Symthaea

Symthaea already contains active-inference, expected-free-energy, attention, and Markov-boundary machinery. RTL Lab is deliberately isolated under `research/` so we can reproduce trace mathematics and compare it with existing methods before proposing production integration. It does not replace the active-inference stack and does not claim to establish consciousness.

The nested `Cargo.toml` declares its own Cargo workspace. It is not added to the main Symthaea workspace members.

## Current implementation

`rtl-math` is a dependency-free Rust library containing:

- validated finite row-stochastic kernels;
- ordered observer-window selection;
- first-return trace via a linear solve for `(I - P_HH) X = P_HW`;
- exact state quotient for strongly lumpable partitions, with non-lumpability rejection;
- explicitly approximate barycentric quotient with a finite-horizon abstract-path total-variation certificate;
- controller-induced kernels from action-conditioned transition matrices and a state-conditioned stochastic policy;
- queue-based reachability passes for forward hidden-state discovery and reverse first-hit reachability;
- first-hit cross-frame handoffs with explicit non-arrival mass and conditional expected duration;
- seeded, exact-rational Python property oracle for nested trace composition and first-hit mass conservation;
- expected raw return-step calculation using the same solve;
- finite-horizon joint first-return destination/duration probabilities and tail mass;
- stationary-distribution restriction as an independent trace invariant;
- diagnostics for row-sum error, absolute solve residual, componentwise normalized backward error, and minimum pivot (not a condition estimate);
- pruning of hidden states unreachable from the selected observer window;
- explicit failure when a reachable hidden class is non-transient or prevents almost-sure return;
- tests for the 2026 exact-rational color-chain fixture, all three two-color windows, identity tracing, input validation, reachable and unreachable closed hidden classes, exact and approximate quotient behavior, malformed partitions, and nested trace composition.

Run locally with a Rust toolchain:

```bash
cargo test
cargo run --example color_chain

# Independent exact-rational oracles (Python standard library only)
python3 scripts/verify_handoff.py
python3 scripts/property_oracle.py
python3 scripts/verify_approximate_quotient.py
python3 scripts/verify_return_time_tail.py
python3 scripts/verify_first_hit_time_distribution.py
python3 scripts/verify_phase_type_handoff.py
python3 scripts/verify_handoff_composition.py
python3 scripts/compositional_handoff_transfer.py --seeds 500
python3 scripts/closed_loop_competence_gap.py --seeds 500
python3 scripts/competing_risks_handoff_benchmark.py --seed-start 20261218 --seeds 20 --attempts 800 --test-episodes 3000 --horizon 16 --out /tmp/rtl-competing-risks-results.json
python3 scripts/risk_budgeted_frame_selection.py
python3 scripts/verify_risk_budgeted_frame_selection.py
python3 scripts/verify_typed_certificate_composition.py
python3 scripts/verify_exact_tv_receipts.py
python3 scripts/verify_weissman_tv_receipt.py
python3 scripts/verify_reachable_source_manifest.py
python3 scripts/verify_reachability_properties.py
python3 scripts/verify_assurance_bundle.py
python3 scripts/risk_budgeted_frame_selection.py
python3 scripts/synthetic_switching_frames.py
python3 scripts/piecewise_stationary_frame_bandits.py
```

A path-scoped GitHub Actions workflow, `.github/workflows/rtl-research.yml`, runs the Rust test suite, Python exact-rational oracles, and both synthetic pilots on changes to this research directory. The workflow has been added but its result must be read from the PR checks; no CI pass is claimed here.

## Mathematical contract

For visible states `W` and hidden states `H`, partition a row-stochastic kernel as

\[
P = \begin{bmatrix} P_{WW} & P_{WH} \\ P_{HW} & P_{HH} \end{bmatrix}.
\]

When the hidden block is transient, the first-return kernel is

\[
P^W = P_{WW} + P_{WH}(I-P_{HH})^{-1}P_{HW}.
\]

The implementation solves the corresponding linear system; it does not construct an explicit matrix inverse. For each visible starting state it also returns the expected number of raw transitions until the next visible return. This second quantity is important: the trace kernel preserves the distribution of visible next states, but the reduced chain alone does not retain elapsed-time information.

## Canonical fixture

Use the exact rational color-chain example in the 2026 *Trace Logic and Theory of Computation* working paper. It gives exact traces for `{red, green}`, `{red, blue}`, and `{green, blue}`. See [VALIDATION.md](VALIDATION.md) for the full matrices and a source-audit note about an apparent numerical mismatch in the earlier 2025 example as printed.

## Research plan

- [RESEARCH_PLAN.md](RESEARCH_PLAN.md): proposed conceptual advances and formalization agenda.
- [RECURSION_SCHEMA.md](RECURSION_SCHEMA.md): typed policy/meta-policy structure and the cross-frame handoff problem.
- [FRAME_SEMANTICS.md](FRAME_SEMANTICS.md): distinct semantics for return windows, quotient partitions, sensor maps, and policy-conditioned abstractions.
- [FRAME_OPERATOR_ALGEBRA.md](FRAME_OPERATOR_ALGEBRA.md): proposed type/effect contract for compiling legal observer-frame transformations.
- [APPROXIMATE_ABSTRACTION.md](APPROXIMATE_ABSTRACTION.md): barycentric approximate quotient and finite-horizon abstract-path TV certificate.
- [NUMERICAL_DIAGNOSTICS.md](NUMERICAL_DIAGNOSTICS.md): absolute residual, componentwise backward error, condition-estimation caveats, and solver benchmarks.
- [CLOSED_LOOP_COMPETENCE_PILOT.md](CLOSED_LOOP_COMPETENCE_PILOT.md): deployed-controller competence-gap pilot, flat-outcome baseline, and reproducible script at `scripts/closed_loop_competence_gap.py`.
- [COMPOSITIONAL_HANDOFF_TRANSFER.md](COMPOSITIONAL_HANDOFF_TRANSFER.md): unpracticed route-composition transfer pilot and limitations.
- [MULTI_DESTINATION_COMPETING_RISKS_PILOT.md](MULTI_DESTINATION_COMPETING_RISKS_PILOT.md): censored multi-target event-time, competing-risk, phase-type, and two-stage composition benchmark.
- [RISK_BUDGETED_FRAME_PLANNING.md](RISK_BUDGETED_FRAME_PLANNING.md): chance-constrained frame/operator selection using composable TV-error and compute budgets.
- [TYPED_CERTIFICATE_COMPOSITION.md](TYPED_CERTIFICATE_COMPOSITION.md): fail-closed typed law/certificate-chain checks for stochastic handoff composition.
- [RECEIPT_VERIFICATION.md](RECEIPT_VERIFICATION.md): exact finite-kernel TV receipts and family-wise finite-sample confidence receipts.
- [REACHABLE_SOURCE_MANIFEST.md](REACHABLE_SOURCE_MANIFEST.md): derives complete source-state scopes from finite-kernel positive-probability reachability.
- [ASSURANCE_BUNDLE.md](ASSURANCE_BUNDLE.md): orchestrates kernel-derived scope, exact row-TV, simultaneous statistical receipts and controller provenance.
- [RECEIPT_EXPORT.md](RECEIPT_EXPORT.md): Rust kernel export with controller/state/clock provenance and binary64-to-rational bridge.
- [CLOSED_LOOP_FRAME_CONTROL.md](CLOSED_LOOP_FRAME_CONTROL.md): controller-conditioned handoff, competence-gap attribution, and backward reachability.
- [HANDOFF_SEMANTICS.md](HANDOFF_SEMANTICS.md): first-hit handoff probability, duration, and time-resolved censored distribution.
- [HANDOFF_COMPOSITION.md](HANDOFF_COMPOSITION.md): sequential handoff composition theorem and error-budget contract.
- [PHASE_TYPE_HANDOFF.md](PHASE_TYPE_HANDOFF.md): compact (A,Q,B,C) phase-type representation for complete first-hit time/destination laws.
- [RETURN_TIME_SEMANTICS.md](RETURN_TIME_SEMANTICS.md): joint first-return destination/duration kernel, tail probability, and stationary trace law.
- [SYMTHEA_FEP_INTEGRATION.md](SYMTHEA_FEP_INTEGRATION.md): adapter boundary against current Symthaea FEP APIs and the belief-conditioned policy caveat.
- [VISUALIZER_SPEC.md](VISUALIZER_SPEC.md): synchronized graph, frame, hierarchy, and temporal views.
- [BENCHMARKS.md](BENCHMARKS.md): correctness, performance, and application benchmark suite.
- [BENCHMARK_TARGETS.md](BENCHMARK_TARGETS.md): proposed confirmatory gates and practical improvement targets.
- [SYNTHETIC_RESULTS.md](SYNTHETIC_RESULTS.md): 40-seed coupled switching-frame pilot and dual-clock tradeoffs.
- [SYNTHETIC_BANDIT_RESULTS.md](SYNTHETIC_BANDIT_RESULTS.md): 60-seed piecewise-stationary bandit comparison and its limitations.
- [RELATED_WORK.md](RELATED_WORK.md): foundational theory and tooling.
- [CURRENT_BASELINES_2026.md](CURRENT_BASELINES_2026.md): contemporary competitors and suggested comparisons, dated 2026-12-17.

- [DECISION_VALUE_ASSURANCE_BENCHMARK.md](DECISION_VALUE_ASSURANCE_BENCHMARK.md): synthetic post-selection decision-value benchmark, shift negative control and OGBench confirmation protocol.\n\n## Non-goals for v0.1

- No claim that RTL outperforms state abstraction, hierarchical reinforcement learning, active inference, or POMDP methods.
- No claim that a recursive policy hierarchy is mathematically settled merely because the finite-state trace operator is implementable.
- No consciousness, physics, or real-world autonomy claims from a visualization.
- No self-authorizing meta-policy: policy adaptation and authorization remain separate.
