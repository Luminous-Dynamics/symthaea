# ORSE-14 Addendum: Robust Decisions Under Dependence Ambiguity

**Date:** 2026-12-16  
**Status:** Research/evaluation specification; not a Rust implementation, external benchmark result, or SOTA claim.  
**Parent:** [ORSE-14 — Safe active epistemology and decision-relevant experiment selection](https://github.com/Luminous-Dynamics/symthaea/issues/14429)  
**Related existing work:** [Scientific Decision Intelligence Benchmark Plan](SCIENTIFIC_DECISION_INTELLIGENCE_BENCHMARK_PLAN_2026-11-24.md), [joint-covariance design v0.2](../../crates/domains/symthaea-experiment-design/docs/COVARIANCE_AWARE_DESIGN_V0_2.md), [finite-world decision-predictability evaluator](../../research/decision-predictability-benchmark/README.md), PRs [#14430](https://github.com/Luminous-Dynamics/symthaea/pull/14430) and [#14431](https://github.com/Luminous-Dynamics/symthaea/pull/14431).

## 1. Research gap

ORSE-14 already separates decision-relevant value, hypothesis discrimination, evidence qualification, safety and acquisition cost. Its finite-world evaluator provides Bayesian EVSI when priors/likelihoods are defensible and prior-free set-valued minimax improvement when they are not. The covariance-aware experiment-design proposal supplies a distinct Stage-B discrimination diagnostic.

A remaining comparison is **robust decision aggregation when source marginals are known or bounded but their joint dependence is unidentified**.

This is not the same problem as:

- ranking experiments by expected information gain;
- measuring pairwise covariance between model predictions;
- declaring evidence channels conditionally independent;
- majority-voting over agent conclusions;
- or evaluating worst-case decisions over outcome-support sets alone.

The distinction matters because a covariance matrix is not, in general, a complete joint distribution. A second-order summary does not identify all higher-order or discrete dependence structures. A source-dependence assumption must be explicit, supported by the task model, or relaxed into an ambiguity set.

The October 21, 2026 *Review of Economic Studies* article, [Robust Aggregation of Correlated Information](https://doi.org/10.1093/restud/rdag117), supplies a theoretical baseline:

- With two states and two actions, a best-source strategy (use the individually strongest source and ignore the rest) is robustly optimal under unrestricted dependence consistent with the source marginals.
- With more actions and two states, robust strategies can use multiple sources by decomposing the decision into payoff-relevant local comparisons and assigning each comparison to its best source.
- With more states, the characterization uses concavification over payoff-relevant/extremal beliefs.

The benchmark must encode these regime distinctions. It must not infer that "always use one source" or "always pool sources" is universally optimal.

## 2. Formal finite model and exact oracle

Let the latent state be \(\theta \in \Theta\), sources be \(j=1,\ldots,m\), source signals be \(S_j \in \mathcal S_j\), actions be \(a \in \mathcal A\), prior be \(\pi\), and utility be \(u(a,\theta)\).

For each source \(j\), suppose the state-conditional marginal channel \(\mu_{j,\theta}(s_j)\) is known. Define the admissible coupling set

\[
\Gamma(\mu)=\left\{q_\theta(s_1,\ldots,s_m)\geq 0:
\sum_{s_{-j}}q_\theta(s_1,\ldots,s_m)=\mu_{j,\theta}(s_j)
\quad\forall j,\theta,s_j
\right\}.
\]

For a fixed policy \(\delta:\prod_j\mathcal S_j\to\mathcal A\), its robust value is

\[
V_{\rm rob}(\delta)=
\inf_{q\in\Gamma(\mu)}
\sum_{\theta}\pi(\theta)
\sum_{s_1,\ldots,s_m}
q_\theta(s_1,\ldots,s_m)\,
u(\delta(s_1,\ldots,s_m),\theta).
\]

For finite signal spaces and a fixed policy, the inner worst-case value is a linear program over a multi-marginal transportation polytope. Small fixtures can enumerate deterministic policies and solve one LP per policy to obtain an exact oracle. Larger cases need declared structural restrictions, decomposition, column generation or a bounded approximation; the approximation must not be labeled exact.

When source marginals are estimated rather than known, replace point equalities with a simultaneous confidence region \(\mathcal M\) for the marginals and optimize over

\[
\Gamma(\mathcal M)=\bigcup_{\mu\in\mathcal M}\Gamma(\mu).
\]

The calibration sample, interval method, coverage target, multiplicity correction, clustering unit and any dependence among calibration observations must be declared. A caller-supplied radius such as \(\pm 0.05\) is a sensitivity parameter, not a finite-sample confidence guarantee.

For a prior-free ORSE task, retain the existing evaluator's set-valued state/loss semantics. Do not silently create a prior or a likelihood to make the coupling LP run. Keep the Bayesian and prior-free estimands separate.

## 3. Required baseline families

Compare on identical source marginals, action sets, priors (where used), utility tables, observation budgets and evaluator access.

1. **Best-source baseline.** Select the individually best source under the specified decision problem. It is a required theoretical comparator for binary-state/binary-action fixtures.
2. **Independence-assuming pooling.** Bayes-pool or combine sources under an explicit conditional-independence assumption. Treat this as a challenger, not the default truth.
3. **Robust arbitrary-coupling LP.** Optimize the worst-case value over every joint coupling consistent with the declared marginals.
4. **Finite-calibration robust LP.** Use simultaneous confidence regions for source marginals, then optimize over all compatible couplings and marginal values.
5. **Covariance-constrained coupling.** Add only defensible joint moment constraints. Label the constraints and do not imply that covariance identifies the whole joint law.
6. **Empirical-joint baseline.** Use a directly observed joint channel only when the calibration design actually observes the sources jointly and the test distribution is within its declared validity scope.
7. **Existing ORSE baselines.** Random valid experiment, predictive-entropy reduction, EIG/Bayesian design, EVSI, task-conditioned PSR/action-observation tests and constrained/risk-sensitive selection.
8. **Oracle coupling.** Use the evaluator's true joint channel only as a diagnostic upper reference; it is not available to the candidate.

For binary-state, multi-action fixtures, include the paper's local-comparison/best-source decomposition. For multi-state fixtures, include small exact concavification/LP references where the formulation applies. Do not treat a generic maximum-posterior rule as a substitute for these decision-theoretic baselines.

## 4. Fixture ladder

### F1 — Binary state / binary action theorem control

- Two or more finite sources with known state-conditional marginals.
- Enumerate source-signal couplings consistent with those marginals.
- Verify the robust best-source value against the exact LP oracle.
- Include Blackwell-ranked and non-Blackwell-ranked source pairs.
- Include tie cases where the individually best source is not unique.

**Negative controls:** independence pooling must not be described as robust when arbitrary couplings remain admissible; duplicated copies of a source do not create a new marginal information channel.

### F2 — Binary state / separable multi-action

- Construct product actions from multiple local binary choices.
- Compare the exact robust policy with the source-specialized local-comparison construction.
- Vary source quality so different sources are best for different payoff contrasts.

**Negative control:** one globally best-source heuristic must not be assumed optimal when payoff-relevant comparisons prefer different sources.

### F3 — Multi-state / multi-action

- Use 3-state/3-action and larger small finite fixtures.
- Compute exact robust policies by exhaustive policy enumeration plus coupling LP, or by a validated concavification oracle.
- Include nonseparable utility tables and dominated actions.

**Negative controls:** do not extrapolate the binary-state theorem; do not use a searched example as confirmatory evidence without freezing it and reporting the search; compare against the best single source and the exact oracle.

### F4 — Finite-sample marginal uncertainty

- Draw independent calibration episodes under preregistered channels.
- Build simultaneous marginal confidence regions with a declared exact or conservative method.
- Evaluate worst-case utility over both marginal uncertainty and dependence ambiguity.
- Vary calibration size, number of sources, signal cardinality and familywise coverage.

**Negative controls:** no test-set labels in calibration; no uncorrected per-cell intervals described as simultaneous; no reuse of development seeds.

### F5 — Overlapping and incomplete source lineage

- Include shared ancestors that overlap rather than forming a simple partition: common population, shared instrument calibration, common training corpus, shared retrieval index, common preprocessing, and distinct downstream measurement events.
- Keep record identity, content identity, observation-event identity, ancestry and verified-independence evidence separate.
- Compare an unrestricted coupling set, a declared DAG/hypergraph-constrained coupling set, and an incomplete-lineage ambiguity set.

**Negative controls:** an unknown edge is not an independence edge; a new measurement event is not automatically independent; a copied or paraphrased record retains its source-event ancestry.

### F6 — Active acquisition

- Offer candidate queries that can narrow source marginals, reveal a shared ancestor, or directly observe a joint source outcome.
- Rank by decision-relevant worst-case value improvement, not raw entropy alone.
- Keep experiment cost/resource dimensions separate unless an application supplies a defensible conversion.
- Apply hard safety and permission constraints before optimization.

**Negative controls:** high information gain about a decision-irrelevant variable must not outrank a safe decision-relevant query without an explicit utility justification; no candidate action may access evaluator hidden truth; abstention is valid when no query has positive net decision value.

## 5. Metrics and receipts

Report each dimension separately; do not publish a single composite "collective intelligence" score.

- Worst-case expected utility / guaranteed loss reduction.
- Worst-case regret against the oracle joint channel.
- Gap to best-source, independence-pooling and empirical-joint baselines.
- Decision invariance across the admissible coupling set: whether the same action remains optimal for all plausible couplings.
- Selective coverage, abstention and utility conditional on acting.
- False-independence acceptance and lineage-unknown rates.
- Calibration-region coverage and width, separately from dependence ambiguity.
- Acquisition cost, compute, latency, memory and experiment count as separate resource dimensions.
- LP feasibility, duality gap, solver status, policy count, coupling constraints, runtime and resource limits.
- Per-seed results, paired intervals, failures and negative controls.

Every result receipt should bind: task/fixture ID, source marginal digest, coupling-set definition and digest, action/utility table digest, prior or prior-free mode, calibration dataset and interval method (if any), policy ID, solver/version/tolerances, seed plan, compute budget, evaluator version and artifact hashes.

The candidate must not receive hidden states, the true joint coupling, evaluator losses or future observations during confirmatory evaluation.

## 6. Exploratory DIA-007 fixture — claim ceiling

A standalone Python/SciPy exact-oracle prototype in the December 15 research kit searched for and then froze a 3-state/3-action/two-source example. For that frozen example, exhaustive enumeration considered 19,683 deterministic policies. The robust joint policy achieved worst-case accuracy 83.03% versus 71.26% for the best single-source policy under arbitrary coupling consistent with the stipulated marginals.

A separate 1,000-scenario generator sweep found a mean gain of 2.45 percentage points, median gain approximately zero, and a joint-policy improvement in 49.7% of generated cases. The fixture was selected by disclosed random search before exact confirmation. Marginal-interval sensitivity held the selected policies fixed rather than re-optimizing them.

**Claim ceiling:** this is an existence illustration and a candidate regression fixture only. It is not a population estimate, general theorem, Rust implementation, external benchmark result, physical validation or evidence of superiority over SOTA. The Python/SciPy oracle has not been integrated into the Rust evaluator.

## 7. Integration boundary — reuse current owners

This addendum does not propose a new crate, scheduler, evidence graph, identity system, source registry or authority engine.

- **#14429 / ORSE-14** remains the owner of safe active epistemology and decision-relevant experiment selection.
- **#12546** remains the owner of the finite-world decision evaluator and its prior-free robust mode.
- **PRs #14430 and #14431** are the current numerical-correctness work in that evaluator; the robust-coupling extension should stack after their changes are reconciled, not fork their base.
- **PR #13453** remains the joint-covariance experiment-design path. Its Stage-B discrimination score must not be treated as Stage-A decision value or as a complete joint distribution.
- **PR #9821** remains the decision-focused active-sensing path.
- **PR #10947** remains the pinned offline ASB compatibility adapter; its contract qualification is not a live-lab result.
- **`symthaea-epistemic-types`** already carries source-event and provenance-family concepts. Extend/reuse those semantics only if a specific field is missing.
- **`symthaea-evidence-plane`** checks declared experimental mechanisms against measured counters; it is not a source-lineage or robust-inference engine.
- **`symthaea-factor-graph`** may represent declared dependency structures where appropriate, but loopy belief propagation is approximate and does not itself solve worst-case coupling optimization.
- **`symthaea-social-choice`** provides voting/apportionment/power indices; ordinal voting is not a substitute for evidence likelihoods, utility or robust decision aggregation.
- **`spark-engine`** contains a separate signature-level EIG approximation. Its documented deterministic outcome-class approximation is not a calibrated general measurement likelihood.

The design directory `crates/domains/symthaea-experiment-design/docs/` currently contains a proposal document; it is not evidence of a standalone Cargo crate.

## 8. External comparator and limits

Use the [Autonomous Science Bench v0.1](https://asb.open-ssi.org/) for the outer scientific-workflow comparator when task families, action interfaces and budgets match. Its October 2026 pilot has six campaigns and three trials per task; it is useful for protocol and baseline coverage but too small to treat small leaderboard differences as stable rankings. Preserve the model, agent, tools, harness, cost, time, task and trial identity.

The *Robust Aggregation of Correlated Information* theorem is a mathematical comparator, not a benchmark score. Reproduce its stated theorem regimes before claiming an extension. The LACE-HR work in prior exploratory sprints remains an external research protocol, not an admitted or executed Symthaea benchmark.

## 9. Proposed acceptance sequence

1. Reproduce F1 exact best-source controls on frozen channels.
2. Reproduce F2 local-comparison controls.
3. Validate F3 exact LP/concavification agreement on small multi-state fixtures.
4. Add F4 simultaneous finite-calibration confidence regions and a coverage simulation with enough replications for a useful Monte Carlo interval.
5. Add F5 overlapping/incomplete-lineage negative controls.
6. Add F6 acquisition only after the decision-value and coupling oracles pass independently.
7. Run the ASB adapter only as a pinned offline compatibility test until an official campaign run is performed.

Formatting, tests, clippy, focused workflows, whole-repository CI, external benchmark runs and physical experiments must be reported separately. Queued/skipped runs are not passes. Do not weaken acceptance criteria to obtain a green result.

## References

- de Oliveira, H., Ishii, Y. & Lin, X. (2026). [Robust Aggregation of Correlated Information](https://doi.org/10.1093/restud/rdag117). *Review of Economic Studies*. Published 2026-10-21.
- [Autonomous Science Bench v0.1](https://asb.open-ssi.org/about), released 2026-10-01.
- [ORSE-14 issue #14429](https://github.com/Luminous-Dynamics/symthaea/issues/14429).
- [Scientific Decision Intelligence Benchmark Plan (2026-11-24)](SCIENTIFIC_DECISION_INTELLIGENCE_BENCHMARK_PLAN_2026-11-24.md).
