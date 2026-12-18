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

## Robust dependence coupling oracle

The companion module `src/coupling.rs` provides a bounded exact oracle for small
finite problems where state-conditional source marginals are declared but the
cross-source joint dependence is unidentified.

- It enumerates canonical joint signal profiles and solves a separate
  multi-marginal transportation LP for each hidden state.
- The returned witness includes a feasible worst-case joint distribution;
  every marginal and normalization constraint is checked after solving.
- It compares a fixed deterministic policy, exhaustive deterministic-policy
  optimization (subject to a hard policy-count cap), best-single-source
  policies, and an independence-assuming pooled policy.
- Independence pooling is a challenger baseline only. Its policy is evaluated
  again against the unrestricted coupling set.
- The binary-state/binary-action theorem control is a frozen unit test; the
  module does not generalize that theorem to multi-action or multi-state cases.

The solver is a private, dependency-free two-phase simplex implementation for
small benchmark fixtures. Joint-cell, outcome, action, state, policy and pivot
limits are enforced. It is not a production optimizer, not a replacement for
the Bayesian/prior-free evaluators, and not a universal multi-agent aggregation
rule. Finite-sample marginal confidence regions, covariance-constrained
couplings, empirical joint-channel calibration, and active acquisition remain
separate follow-on work.

Run the existing focused checks:

```bash
cargo fmt --manifest-path research/decision-predictability-benchmark/Cargo.toml -- --check
cargo test --manifest-path research/decision-predictability-benchmark/Cargo.toml --locked --all-targets
cargo clippy --manifest-path research/decision-predictability-benchmark/Cargo.toml --locked --all-targets -- -D warnings
```

## Interval-identified source marginals

The same module also exposes `BoundedCouplingProblem` and
`evaluate_policy_robust_with_marginal_intervals`. Each source/outcome/state
marginal is constrained to a declared closed interval. The LP optimizes over
all joint distributions satisfying both the interval constraints and
normalization, so this ambiguity set covers uncertainty in the marginals as
well as unidentified cross-source dependence.

Every result carries a `MarginalCalibrationReceipt` with:
- calibration method and dataset digest;
- one positive sample-size and sampling-unit record for every source × state
  calibration stratum;
- the declared simultaneous scope digest and multiplicity method;
- the caller-declared nominal simultaneous coverage.

The receipt is checked for completeness and well-formed fields, then carried
through to the result. **It is not independently authenticated or statistically
certified by this evaluator.** In particular, a syntactically valid receipt
does not prove that the interval procedure has the advertised simultaneous
coverage. That requires a separately qualified calibration pipeline, correct
sampling assumptions, an appropriate simultaneous interval construction, and
independent coverage evaluation.

### Constructing simultaneous finite-sample intervals

The module provides `build_hoeffding_bounded_problem`, which constructs
state-conditional source-marginal intervals from per-source/per-state
multinomial calibration counts. For each declared source × state × outcome
probability cell, it uses a two-sided Hoeffding radius

```
epsilon = sqrt( ln(2 K / alpha) / (2 n) )
```

where `K` is the total number of cells, `alpha = 1 - coverage` is the
familywise error budget, and `n` is that source/state stratum's sample size.
Each empirical category frequency receives
`[max(0, p_hat - epsilon), min(1, p_hat + epsilon)]`. A union bound over all
`K` cells gives simultaneous coverage at least the declared level, conditional
on **IID sampling units within each source/state stratum**. The union bound does
not require independence between the probability cells or across strata.

The builder refuses to run unless the caller explicitly attests to the IID
sampling-unit assumption. This is an attestation, not an audit: the evaluator
cannot infer whether episodes overlap, observations are temporally dependent,
units are clustered, sampling was adaptive, or a stratum was selectively
collected. Do not use this method for such data without a sampling design and
a separately qualified dependence-aware interval method. The dataset and
simultaneous-scope hashes are carried as caller-provided provenance; they are
not cryptographically authenticated here.

The result's field
`conditional_simultaneous_coverage_lower_bound` is deliberately named to
make the assumption explicit. It is a theorem-backed lower bound **if** the
declared sampling conditions hold, not a measured coverage result. The returned
intervals are then passed to the same unrestricted-coupling LP; no cross-source
independence is introduced.

For a target common half-width `delta`, the companion
`required_hoeffding_sample_size(K, alpha, delta)` returns the smallest integer
`n` satisfying the bound. For example, with eight cells, 95% simultaneous
coverage and target half-width 0.10, it requires 289 IID units in every
source/state stratum. This is a conservative equal-stratum planning number;
unequal designs can use their own `n` values, with the widest resulting radius
reported in the evaluation.

**Statistical comparison roadmap:** Hoeffding + Bonferroni is the simple,
distribution-free correctness baseline, not the final efficiency target.
Compare it on preregistered coverage simulations and width against exact
Clopper–Pearson intervals with a simultaneous correction, Goodman-type
multinomial intervals, Sison–Glaz, and cluster/block-aware methods when
sampling dependence is present. Report simultaneous coverage and interval
width separately. An interval method that is narrower but misses its advertised
coverage is not an improvement.

The interval path has regression controls for:
- degenerate intervals reproducing the exact-marginal evaluator;
- widening an ambiguity set not improving a fixed policy's worst-case loss;
- infeasible lower/upper probability mass;
- malformed intervals and incomplete/duplicated calibration strata;
- marginal feasibility of returned joint witnesses.

The interval result also echoes the exact `source_marginal_bounds` used in
the evaluation, so the returned witness can be audited against the precise
admissible set rather than only a calibration receipt. The interval path now
includes exhaustive deterministic-policy optimization for small problems,
subject to the same explicit policy-count cap as the point-marginal oracle.

The point-marginal and interval-marginal results are separate estimands. Do not
compare them as if they used the same information set. Do not label an arbitrary
interval or caller-supplied radius a finite-sample confidence region.

### Hoeffding versus exact binomial intervals

The reproducible width-profile comparator is
`reference/interval_width_comparison.py`; the frozen results are in
`reference/interval_width_comparison.json`. Run it with Python 3, NumPy and
SciPy:

```bash
python3 research/decision-predictability-benchmark/reference/interval_width_comparison.py \
  > research/decision-predictability-benchmark/reference/interval_width_comparison.json
```

It compares the Hoeffding/Bonferroni radius with two-sided exact
Clopper–Pearson intervals plus the same Bonferroni familywise correction, over
8, 32 and 128 probability cells, six sample sizes and a fixed grid of empirical
proportions. On that grid, Clopper–Pearson's mean half-width ranges from about
40% to 49% of the Hoeffding radius; its maximum half-width on the grid ranges
from about 80% to 86%.

This is a deterministic **interval-width profile**, not a coverage simulation
or empirical calibration study. It does not show that observed coverage is
better, nor does it validate IID sampling. Both methods have simultaneous
coverage guarantees under their declared per-cell sampling assumptions and
the Bonferroni union bound.

The Rust module now exposes `build_clopper_pearson_bounded_problem` alongside
`build_hoeffding_bounded_problem`. It computes equal-tailed endpoints from
`Beta(alpha_cell/2; k, n-k+1)` and
`Beta(1-alpha_cell/2; k+1, n-k)`, with the standard zero/all-success
boundary cases, where `alpha_cell = alpha/K`. The implementation uses a
dependency-free regularized incomplete-beta continued fraction, Lanczos
log-gamma, and reflected bisection quantiles. It has explicit convergence
limits and rejects sample counts outside the exact integer range of `f64`.

Rust tests pin SciPy/Boost-equivalent values for boundary and interior counts,
check binomial reflection symmetry across multiple sample sizes, verify
monotone widening as simultaneous coverage increases, and compare the
Clopper–Pearson builder with the Hoeffding builder on the same calibration
fixture. The fixed-grid width profile motivates the exact method; these
numerical tests qualify this implementation for the small research fixtures
used here, not every extreme parameter regime.

The simultaneous guarantee remains conditional on IID sampling units within
each source/state calibration stratum. Bonferroni controls the familywise
probability across all source × state × outcome cells; no cross-source
independence is assumed. Coverage and interval width remain separate metrics.

### Simultaneous coverage Monte Carlo

`reference/simultaneous_coverage_monte_carlo.py` and its frozen output
`reference/simultaneous_coverage_monte_carlo.json` run a fixed-seed IID
Monte Carlo experiment comparing Hoeffding/Bonferroni,
Clopper–Pearson/Bonferroni, and Goodman's Wilson-score/Bonferroni candidate.
Reproduce it with Python 3, NumPy and SciPy:

```bash
python3 research/decision-predictability-benchmark/reference/simultaneous_coverage_monte_carlo.py \
  > research/decision-predictability-benchmark/reference/simultaneous_coverage_monte_carlo.json
```

The simulation uses four binary and two ternary source/state designs,
nominal 95% simultaneous coverage, and 200,000 replications per scenario.
The familywise cell count is recomputed as the sum of category counts across
the four strata: K=8 for binary designs and K=12 for ternary designs.

| Scenario | K | Clopper–Pearson | Goodman | Hoeffding |
|---|---:|---:|---:|---:|
| Balanced binary | 8 | 98.599% | 97.461% | 99.905% |
| Rare binary | 8 | 99.5135% | 95.139% | 100.000% observed |
| Small unequal strata | 8 | 99.1165% | 97.2545% | 99.970% |
| Heterogeneous larger binary | 8 | 98.5925% | 97.144% | 99.964% |
| Balanced ternary | 12 | 97.021% | 96.0375% | 99.868% |
| Rare / near-certain ternary | 12 | 98.013% | **92.325%** | 99.932% |

Wilson 95% intervals for Monte Carlo error and per-stratum diagnostics are
recorded in the JSON. Hoeffding is substantially more conservative in these
scenarios. Clopper–Pearson remains above 95% in all six simulated designs.
Goodman's asymptotic score intervals are shorter, but the rare ternary design
has 92.325% simultaneous coverage (Wilson Monte Carlo interval
[92.208%, 92.441%]), below the nominal target. This is a concrete reason not
to promote Goodman as a default for sparse multinomial data without regime
restrictions or a further correction.

The ternary cases test all category probabilities in each multinomial stratum,
rather than relying on complementary binary cells. This does **not** prove
that actual future data have IID sampling units; observed rates are not
mathematical guarantees. It is not field data or an external benchmark.

Each stratum's synthetic observations are IID categorical draws, and strata
are drawn independently in the simulation. The union-bound guarantee does not
require independence between strata, but it does require IID sampling units
within each source/state stratum. K includes each outcome category across all
source/state strata. Dependent/clustered or adaptive sampling still needs a
separately qualified interval method.

Keep three quantities separate: interval width, single-cell coverage, and
simultaneous familywise coverage. A narrower interval that misses coverage is
not an improvement; a very wide interval that almost always covers may be
decision-useless.

### Candidate simultaneous multinomial methods beyond Bonferroni binomial cells

The current Clopper–Pearson and Hoeffding paths are coordinate-wise binomial
intervals with a union bound over all source × state × outcome cells. They
provide a clean, auditable baseline but can be conservative because they do
not exploit the multinomial simplex constraint beyond interval clipping.

Two established simultaneous multinomial families should be benchmarked
before selecting a replacement:

1. **Goodman (1965)** modifies the Quesenberry–Hurst large-sample intervals
   using a one-degree-of-freedom chi-square quantile corrected by the number
   of categories. Goodman reports shorter intervals than Quesenberry–Hurst at
   common confidence levels while retaining the stated asymptotic simultaneous
   criterion. It is an asymptotic method; do not treat it as an exact
   finite-sample replacement when expected cell counts are small.
   Reference: [Goodman, *On Simultaneous Confidence Intervals for Multinomial Proportions*, Technometrics 7(2), 247–254 (1965)](https://doi.org/10.1080/00401706.1965.10490252).

2. **Sison–Glaz (1995)** uses approximations to rectangular multinomial
   probabilities built from truncated Poisson variables and Edgeworth
   corrections. May and Johnson's review says the method performs well when
   counts are fairly equally dispersed across many categories, and their
   implementation paper describes it as useful for small counts in a large
   number of cells. Its accuracy is still approximation-dependent: the
   original article reports numerical coverage and volume comparisons; those
   results do not provide a universal guarantee for every probability vector
   or sparse regime.
   References: [Sison and Glaz, *Simultaneous Confidence Intervals and Sample Size Determination for Multinomial Proportions*, JASA 90(429), 366–369 (1995)](https://doi.org/10.1080/01621459.1995.10476521); [May and Johnson, *Constructing Two-Sided Simultaneous Confidence Intervals for Multinomial Proportions for Small Counts in a Large Number of Cells*, Journal of Statistical Software 5(6) (2000)](https://doi.org/10.18637/jss.v005.i06).

**Decision:** keep the current exact Clopper–Pearson/Bonferroni method as the
finite-sample reference for IID category observations. Do not yet implement
Goodman or Sison–Glaz as the default. First run a preregistered comparison
over category counts, sample sizes, near-zero probabilities, balanced and
imbalanced vectors, and numbers of source/state strata. Record (a) empirical
simultaneous coverage with Monte Carlo uncertainty, (b) total confidence-region
volume or a clearly defined width proxy, (c) frequency of degenerate intervals,
and (d) compute cost. Any method that misses its nominal familywise coverage
in a regime must be scoped away from that regime or corrected; a narrower
region alone is not evidence of improvement.

A further research branch is a direct multinomial confidence region
`{p_i >= 0, sum(p_i)=1}` with simultaneous likelihood-ratio or exact
multinomial inversion, followed by optimizing the coupling LP over the region
rather than a Cartesian product of marginal intervals. This can exploit the
simplex geometry directly, but it changes the ambiguity set and must be
compared as a distinct estimand, not silently substituted into the existing
interval API.

## Frozen multi-state / multi-action dependence reference

`reference/f3_binary_coupling_sweep.py` is an independent research reference
for two binary information sources and three hidden states / three actions.
It uses the exact Frechet interval for the 2×2 state-conditional coupling
polytope, then checks the frozen fixture's selected robust joint and
best-single-source policies with SciPy/HiGHS LPs.

Reproduce it in an environment with Python 3, NumPy and SciPy:

```bash
python3 research/decision-predictability-benchmark/reference/f3_binary_coupling_sweep.py \
  > research/decision-predictability-benchmark/reference/f3_binary_coupling_sweep.json
```

The frozen fixture was the first qualifying case in a disclosed 1,000-case
generator sweep (seed 14437; threshold: joint policy improves worst-case
expected loss by more than 0.08). Its worst-case expected losses are
0.2485377259 for the joint deterministic policy and 0.3460878904 for the best
single-source policy. SciPy/HiGHS agrees with the Frechet calculation to the
printed precision.

The generator sweep is intentionally reported alongside the selected case:
the joint policy beats the best single-source policy in 12.1% of generated
scenarios, has median gain zero, mean gain 0.0034994 loss units, and 90th
percentile gain 0.0059863. The selected fixture is an **existence regression**,
not representative evidence; the sweep is one declared synthetic generator,
not a real-world prevalence estimate or an external leaderboard. Its purpose
is to test that the evaluator can represent regimes where multi-source
dependence-robust decisions help, without implying that pooling is generally
superior.

### Three-source / three-outcome independent LP oracle

The frozen Rust 27-cell test `three_sources_and_three_outcomes_are_supported_with_witness_check`
has an independent SciPy/HiGHS reference in
`reference/ternary_three_source_lp.py` and
`reference/ternary_three_source_lp.json`. Reproduce it with:

```bash
python3 research/decision-predictability-benchmark/reference/ternary_three_source_lp.py \
  > research/decision-predictability-benchmark/reference/ternary_three_source_lp.json
```

For the fixed policy (action `x` iff the canonical profile index is divisible
by three), HiGHS returns state-wise worst-case losses 0.60 and 0.30, producing
prior-weighted loss 0.42. Both state witnesses normalize to one and the maximum
marginal residual is approximately `5.6e-17`. This is a numerical oracle for
one fixed small synthetic policy, not a general performance or benchmark claim.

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


## History-conditional evidence updates

The additive `src/history.rs` module evaluates finite sequential evidence using

\[
P(y_t \mid \theta, y_{<t}, c_t),
\]

where the conditioning key is the exact ordered observation prefix and channel. It is intended for sequences in which a later report may be copied, transformed, or otherwise dependent on earlier evidence.

- A history row supplies a complete normalized outcome distribution for every declared hidden state.
- The posterior is updated in log space.
- Duplicate channel/history keys, malformed likelihoods, impossible sequences, unknown outcomes, and unmodeled prefixes are rejected.
- **There is no fallback to multiplying marginal likelihoods or assuming conditional independence.**
- The module is evaluator-side; hidden likelihoods and posterior results must not be exposed to the candidate.

The existing `EvaluatorWorld`, `evaluate_candidate`, and one-step probe-EVSI paths are unchanged. This is a primitive for a later history-conditional sequential-EVSI adapter, not a second scheduler.

Focused Rust tests cover copied-report double-counting, a genuinely fresh conditional probe, shared-noise dependence, missing-prefix rejection, duplicate keys, per-state normalization, impossible sequences, order sensitivity, and long-history log-space stability. The Python standard-library reference tests and frozen shared-noise sweep are run in the focused workflow.

Run the standalone checks:

```bash
cargo fmt --manifest-path research/decision-predictability-benchmark/Cargo.toml -- --check
cargo test --manifest-path research/decision-predictability-benchmark/Cargo.toml --locked --all-targets
cargo clippy --manifest-path research/decision-predictability-benchmark/Cargo.toml --locked --all-targets -- -D warnings
```

Local reference fixture (Python standard library only): `reference/history_conditional_reference.py`. The fixture demonstrates that a copied second report leaves a 0.9/0.1 posterior unchanged, while naïve independent multiplication would produce approximately 0.9878/0.0122. A separate exact binary identifiability fixture shows that post-capture drift is invisible in the historical-report marginal (TV = 0) but distinguishable with a fresh current-state anchor (TV = 0.128). This is a synthetic known-answer demonstration, not live-data calibration or a general identifiability guarantee.

Related work: Symthaea [#14426](https://github.com/Luminous-Dynamics/symthaea/issues/14426) (sequential evidence dependence), [#14429](https://github.com/Luminous-Dynamics/symthaea/issues/14429) (ORSE-14 active epistemology), and Mycelix [#6917](https://github.com/Luminous-Dynamics/mycelix/issues/6917) (typed evidence-dependency graph). This module does not implement those broader workstreams.


The implementation also enforces aggregate input bounds in addition to per-field limits: at most 500,000 total stored history-prefix signals and 100,000 row-outcome × state likelihood cells. The exact-prefix table is intentionally a small finite evaluator representation; its storage can grow with the number and length of distinct histories. Larger applications need a separately qualified parameterized conditional model or validated sufficient-state representation, not simply larger limits. The public error type implements `Display` and `std::error::Error`.


## External benchmark positioning and v0.6 research notes

- [ORSE-14 / Observer Dynamics v0.6 — history-conditional evidence](../../docs/research/ORSE14_HISTORY_CONDITIONAL_EVIDENCE_V0_6_2026-12-17.md)
- [ORSE-14 external benchmark and state-of-the-art map](../../docs/research/ORSE14_EXTERNAL_BENCHMARK_MAP_2026-12-17.md)
- [Action-bound sequential EVSI follow-on specification](../../docs/research/ORSE14_ACTION_BOUND_SEQUENTIAL_EVSI_SPEC_V0_1_2026-12-17.md)

The independent standard-library Python fixture is now covered by a no-dependency `unittest` suite in `reference/test_history_conditional_reference.py`. The focused workflow runs the history, shared-noise and JSONL fixture suites in addition to Rust formatting, tests and strict Clippy. The versioned five-case fixture corpus is under `reference/history_dependence_v0_1/`.
