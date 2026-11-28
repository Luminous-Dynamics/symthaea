# CMAQ-065 — Anytime-valid assurance for adaptive multi-stream acquisition

Status: research design and qualification contract. C065 is a statistical-assurance extension to existing adaptive-sensing programmes. It is not a new sensor scheduler, sensor driver, active-sensing task generator, physical trace-replay engine, observation ledger, or resource-cost framework.

## 1. Research question

Can existing adaptive acquisition policies choose **which sensors/assets to observe next** under a hard acquisition budget while preserving an auditable fleet-level anytime false-alarm guarantee, and improving worst-stream detection delay per unit of sensing cost?

This is distinct from C064:
- C064 allocates computation across analysis actions after the current pair/observation is available.
- C065 studies the statistical validity of policies that decide whether and when the observation itself becomes available.

Adaptive acquisition changes the observed filtration and may produce informative missingness. Qualification must use wall-clock time, acquisition cost and blind intervals, not merely the number of sampled records.

## 2. Existing ownership — compose, do not duplicate

C065 consumes and extends these existing programmes:

| Existing owner | What it owns | C065 relationship |
|---|---|---|
| #9817 EDGE-ACTIVE-SENSING-001 | Decision-focused value-of-information sampling, event/task generator, complete sensing-and-compute resource vector, edge Pareto benchmarks | Primary acquisition policy and cost/task adapter |
| #9948 HARTH label-hidden active-sensing replay | Causal participant-trace replay, sensor mask/sleep decisions, hidden-label custody, participant-held-out splits | Real-data trace adapter and leakage controls |
| #14340 MEL-HEAR-018 | Sequential active-listening measurement sequences, stop decisions and time/compute/energy/human-review budgets | Multi-step evidence-acquisition adapter |
| #13298 SEMI randomized metrology audit | Positive-probability randomized residual-population audits, inclusion probabilities and design-based estimators | Population-estimation/audit adapter |
| #13955 SEMI observation-process ledger | Acquisition state, known selection design, K1 qualification, feedback retention, independent audit and bitemporal availability receipts | Observation/provenance ledger; do not recreate |
| C053/C056 | Compositional fleet risk and typed null contracts | Global risk and null authority |
| C059/C063 | Matched streams, exact finite-sample calibration, canonical manifest and common report | Qualification/reporting backbone |
| C060/C062/C064 | Predictable within-stream experts, localization and adaptive compute allocation | Per-stream detector and compute-policy components |

The C065 contribution is the cross-domain **sampling-policy / filtration / anytime-evidence contract**, plus tests and matched statistical comparisons. It must not introduce a second action scheduler, EVSI implementation, sensor-cost model, HARTH/SKAB/TEP ingestion pipeline, physical energy ledger, or randomized audit estimator.

## 3. Two separate inferential questions

Adaptive sensing commonly conflates two problems. C065 keeps them separate.

### A. Sequential detection under predictable acquisition

Can we detect a registered change under a sampling policy while controlling the probability of any false alarm over time and across a fleet?

This is the anytime-valid evidence problem. It requires a predictable observation schedule and a conditionally valid e-factor for every selected observation.

### B. Population estimation under adaptive sampling

Can we estimate fleet-wide prevalence, mean loss, quality or process parameters from a sample that intentionally over-represents uncertain/risky units?

This is a design-based estimation problem. It requires known inclusion probabilities, positivity and often a randomized audit. A valid e-process for detection does **not** make the adaptively sampled data representative of the fleet. Conversely, Horvitz–Thompson/Hájek weights do **not** automatically give an anytime-valid detection process.

C065 reports these as separate outputs. Reuse #13298 and #13955 for the second problem; do not build a parallel estimator or ledger.

## 4. Anytime-valid fleet evidence construction

Let ℱ_(t-) be the complete information before the next acquisition decision, including:
- all previously observed values and monitor states;
- all acquisition decisions, probabilities, costs and availability states;
- the complete RNG/policy state;
- timestamps and data already arrived;
- any context metadata legally available before the next sample.

Let J_t be the selected stream/sensor (or a selected set with a declared sampling order). J_t must be ℱ_(t-)-measurable, or selected using fresh randomness independent of the not-yet-observed measurement conditional on ℱ_(t-). A scheduler must not inspect the response it is choosing whether to acquire.

For each stream j, assume its registered monitor has a nonnegative process M_(j,t), updated only when that stream is observed. On an acquisition of stream j:

    M_(j,t) = M_(j,t-) * F_(j,t)

On a skipped acquisition:

    M_(j,t) = M_(j,t-)

The selected factor must satisfy the actual conditional null:

    E[F_(j,t) | complete pre-acquisition information,
                 selection event, observed context] <= 1

and must be nonnegative. The exact conditioning set is crucial: selection based on previous data or pre-observation context is permitted only when conditional paired equality / conditional centering remains true after conditioning on that information. Informative outcome-dependent dropout, cross-stream common causes and post-selection context may invalidate a naïve per-stream argument.

If every M_j is an e-process relative to the same global arrival-time filtration under the global all-stream null, a fixed normalized fleet mixture

    E_t = sum_j pi_j M_(j,t),  pi_j >= 0, sum_j pi_j = 1

is an e-process without requiring independence between stream processes. Ville's inequality gives one fleet-level threshold 1/alpha.

A candidate family-wise stream-declaration rule is:

    M_(j,t) >= 1/(alpha*pi_j)

for a fixed preregistered prior. By Ville plus a union bound, this controls the probability of any stream-specific false declaration at alpha, provided each M_j is an e-process under its registered null and the prior masses are fixed. Its exact interaction with C053 fleet scopes, stream-specific nulls and heterogeneous exposure must be independently reviewed before implementation claims.

### Required conditions

- Stream selection is decided before the selected current response is observed.
- Selection probability, RNG state, stream identity, availability, acquisition timestamp, sensor cost and action receipt are recorded.
- The selected stream's conditional null remains valid given the entire pre-acquisition filtration and the selection event.
- Unselected streams receive no observation update. Do not create zero observations, forward-fill skipped sensor values or use future interpolation.
- Pre-selection availability is distinct from outcome-dependent dropout. If missingness itself can carry signal, model it as a separately observed process with its own null/e-factor, or state the narrower estimand.
- For simultaneous acquisition of dependent streams, do not multiply their factors as if independent. Use a joint factor with a proved conditional expectation or a sequential within-time filtration/order that makes each factor valid given already observed current measurements.
- Delayed/out-of-order arrivals use an arrival-time filtration; event-time data not yet received cannot influence selection, betting or evidence.
- No current-outcome policy update, adaptive threshold, post-hoc prior/alpha reallocation, or unregistered stream inventory change.

## 5. Adaptive selection and statistical selection bias

The e-process and population estimator are different objects:

| Question | Required record/assumption | Validity tool |
|---|---|---|
| “Did a change occur in a sampled stream?” | Previsible sampling, complete filtration, conditional e-factor | Anytime-valid e-process / fixed-prior fleet mixture |
| “What is the fleet-wide defect or event prevalence?” | Known per-unit inclusion probabilities, positive support and matured labels | Design-based estimator, audit sample, HT/Hájek where justified |
| “Did selection starve a stream or subgroup?” | Full candidate frame, eligibility/availability and acquisition history | Coverage, max blind interval, positivity/starvation audit |
| “Did the sensor physically save energy?” | Actual wake/readout/conversion/transmission traces | Hardware-backed energy measurement, not sample-count proxy |

Do not inverse-probability-weight an e-factor merely because sampling is adaptive; the proof depends on the factor's conditional mean-one property under the selection filtration. Do not use the e-process mixture as a population estimator. Inclusion-probability receipts and randomized audits remain necessary for design-based population claims.

A fixed exploration floor is a coverage policy, not a statistical theorem by itself. Demonstrate positivity and the maximum blind interval for each declared stream class.

## 6. Policy adapters to compare

C065 should consume policy decisions from existing owners and use a small set of protocol baselines:

1. Continuous/full-rate observation as a statistical and operational reference, not a matched-cost competitor.
2. Fixed-rate/round-robin sampling.
3. Random sampling under the same acquisition envelope.
4. #9817 decision-focused/VoI acquisition.
5. #9948 HARTH sensor-mask/sleep policy.
6. #14340 sequential active-listening measurement/stop policy.
7. Contextual/risk-prioritized acquisition from an existing policy owner.
8. Full-observation oracle, diagnostic only.

C065 need not implement the policy optimizers. It adapts their decision receipts into an arrival-time filtration, stream-evidence update and resource/false-alarm report.

Do not assume classical multi-armed-bandit regret is the correct metric. The target is quickest detection / decision quality under sampling constraints, including worst-stream coverage and missed-event cost.

## 7. Benchmark and data adapters

### Synthetic exact-null multi-stream grid

- K in {8, 32, 128, 512} streams.
- Per-time acquisition budget L in {1, 2, 4, 8}; heterogeneous per-stream cost.
- Zero, one, simultaneous and staggered changes.
- One affected stream, sparse subsets, common-mode changes and correlated sensor groups.
- Affected-stream fraction 0.5%, 1%, 5%, 10%, 25%.
- Rare, high-priority, low-visibility and high-cost streams.
- Predictable covariate drift, serial dependence, heteroskedasticity and cross-stream dependence.
- Sensor outages, pre-observation availability, delayed events, out-of-order arrivals and communication loss.
- Negative controls for outcome-dependent selection, informative missingness, RNG leakage, stream ID aliasing and post-hoc budget/prior mutation.

### Reuse existing real-data lanes

- **HARTH:** use #9948 participant-held-out label-hidden trace replay. C065 must not reimplement the data parser or replay engine. Its adapter should ingest only the candidate's causal acquisition receipts and evaluator-side label/trace records.
- **Edge active sensing:** use #9817 synthetic task generator and resource-vector measurements. C065 adds anytime-valid false-alarm qualification only where a meaningful null and e-factor can be registered.
- **Sequential active listening:** use #14340's measurement/stop action receipts and fixed analysis-cost budget. C065 studies evidence validity of stopping/acquisition policies; it does not reproduce the audio analysis stack.
- **Industrial multi-sensor external validity:** SKAB v0.9 and Tennessee Eastman Process are optional event-level source adapters only when not already owned by a programme. Pin exact version/run/fault manifests; use run/source blocks as independent units. They do not establish the direct conditional paired-equality null unless a defensible paired sampling contract is specified.

Real event labels support event recall, localization and operational-cost evaluation. They do **not** prove the synthetic conditional paired null or an anytime theorem. Keep exact-null synthetic qualification separate from real-source external-validity evidence. Offline replay cannot fabricate the unobserved values skipped by a candidate policy.

## 8. Metrics and operating points

**Statistical**
- Global all-stream anytime false-alarm probability and exact finite-horizon intervals.
- Simultaneous family-wise stream bounds; FDR only as a separately registered alternative objective.
- ARL0, distinguished from fixed-horizon Type-I probability.
- WADD/CADD only where the QCD model assumptions and delay definition apply.
- Restricted mean wall-clock detection delay, misses/early alarms and worst-stream delay.

**Acquisition and exposure**
- ASN0 under the null and ASN1 after change.
- Sensor observations, wake count, sensor-hours, bytes/communication, energy and acquisition spend.
- Budget violations, stream/subgroup coverage, starvation duration, exploration frequency and maximum blind interval.
- Latency of selection, acquisition, ingestion and evidence update.
- Event recall / missed-event exposure and alert burden.

For every policy, compare both:
1. matched achieved false-alarm behavior (not merely equal nominal thresholds); and
2. matched acquisition/resource budget.

A common declared budget does not ensure equal achieved sensor use or equal false-alarm rates. Report the realized operating points and uncertainty.

A result with lower mean samples but a worse worst-stream blind interval or false-alarm rate is not a win.

## 9. Industry and statistical comparators

Use:
- Continuous/full-rate CUSUM/GLR-CUSUM or other parametric quickest-detection baselines when their model assumptions are defensible.
- Fixed-rate/round-robin and random sampling.
- Existing #9817 fixed-rate, threshold, uncertainty and decision-focused VoI policies.
- Existing #9948 fixed-rate, random and single-sensor controls.
- Windowed Page-Hinkley/EWMA/KS/MMD/PCA monitoring where those baselines fit the registered event semantics.
- Design-based adaptive sampling + randomized audit for population-estimation claims, reusing #13298/#13955.

Keep guarantees explicit. ARL-calibrated methods, fixed-holdout thresholds, false alerts/hour and time-uniform e-process guarantees are not interchangeable.

## 10. Prospective acceptance gates (not achieved)

- Independently reviewed per-stream selection/filtration proof and fixed-prior fleet-mixture argument.
- Adapter consumes existing policy receipts without creating a second sensor scheduler or ledger.
- Complete selection/RNG/availability/arrival-time provenance; fail closed on uncertain or out-of-order state.
- No false-alarm-bound violation in the registered exact-null grid.
- At least 4x fewer sensor observations than continuous acquisition on selected matched-budget cells.
- At least 20% lower wall-clock restricted mean delay than round-robin on three preregistered sparse/multi-stream alternatives at matched achieved false-alarm behavior and acquisition budget.
- No stream-class starvation and no more than 2pp worst-group event-recall loss versus matched-budget comparators.
- Population-estimation results, if any, use a separate audit/inclusion-probability contract and are not inferred from the e-process.
- Real-source results labelled external-validity evidence, not proof of the synthetic null theorem.

No SOTA or deployment claim is implied before full preregistration, exact-head implementation tests, confirmatory artifacts and independent review.

## 11. Research references

- Halme & Koivunen (18 May 2026), [Multi-Stream Quickest Change Detection: Foundations and Recent Advances](https://www.mdpi.com/1099-4300/28/5/566): predictable stream selection, high-dimensional QCD, sampling/communication constraints, exploration versus exploitation.
- Campuzano et al. (8 November 2026), [Resource-Constrained Adaptive Sampling for Variance Monitoring](https://www.mdpi.com/2673-3951/7/6/248): rule-based/ML acquisition policies; reports ARL0, ASN0 and delay; matching average measurement budgets need not match achieved false-alarm behavior.
- [EDGE-ACTIVE-SENSING-001 #9817](https://github.com/Luminous-Dynamics/symthaea/issues/9817): decision-focused sensing and full resource vectors.
- [HARTH active-sensing replay #9948](https://github.com/Luminous-Dynamics/symthaea/issues/9948): causal sampling and label-hidden participant traces.
- [MEL-HEAR-018 #14340](https://github.com/Luminous-Dynamics/symthaea/issues/14340): sequential active-listening measurements under hard budgets.
- [SEMI randomized audit #13298](https://github.com/Luminous-Dynamics/symthaea/issues/13298) and [observation-process ledger #13955](https://github.com/Luminous-Dynamics/symthaea/pull/13955): design-based selection and measurement provenance.

The literature and existing programmes motivate this extension; they do not prove C065's validity or novelty. Those require exact same-null comparisons and independent review.


## 12. Faithful quickest-detection acquisition baselines

The multi-stream QCD literature contains stronger acquisition policies than uniform random and round-robin. Where their assumptions and data-generating models match, add these as explicit baseline adapters:

1. **Cyclic/rotating acquisition:** rotate across streams with a fixed schedule. Include the asymptotically analyzed cyclic policies as a low-complexity baseline.
2. **CuSum scan-until-reset-or-alarm:** sample one stream until its CuSum statistic resets or crosses a threshold, then move to the next stream. Compare at matched achieved ARL0 and acquisition budget.
3. **Top-L evidence scheduling:** update per-stream statistics and sample the L streams with the largest current evidence/scores.
4. **Exploration-increment policy:** increment unobserved-stream priority/statistics by a fixed Δ to prevent starvation; preregister and sweep Δ on development data only.
5. **Posterior/Thompson acquisition:** choose streams by posterior change probability (e.g. Shiryaev-type statistics) or randomized SR-based policies. Record posterior assumptions and selection randomness.
6. **Chernoff/KL-information acquisition:** select the next stream/action using a past-only estimate of post-change information gain, with deterministic randomized exploration times.
7. **Joint-change/correlation-aware acquisition:** where changes affect cross-stream dependence rather than individual marginals, use a jointly valid likelihood/factor baseline rather than pretending separate stream detectors suffice.

These baselines should be faithfully implemented from their published assumptions, not rewritten as arbitrary heuristics. Many classical sampling-policy results assume independent streams or changes visible in marginal distributions. The reviewed literature separately identifies more general joint-dependence changes; mark a baseline **incompatible** with that scenario rather than reporting a forced apples-to-oranges score.

### QCD criteria versus CMAQ criteria

Traditional quickest-detection work commonly minimizes WADD or CADD subject to an average-run-length constraint ARL0. CMAQ's main contract controls a time-uniform probability of any false alarm with a nonnegative e-process. These are different false-alarm specifications:

- ARL0 = expected time to a false alarm under no change.
- Fixed-horizon Type-I = probability of any false alarm by a finite registered horizon.
- Anytime-valid = probability of crossing the declared threshold at any time is bounded by alpha.
- FDR = expected proportion of false stream declarations among all declarations, a distinct multiple-testing objective.

A method's ARL0 target does not imply an anytime-valid bound. Report ARL0/WADD/CADD in a separate QCD table and include exact finite-horizon/anytime calibration only where the method actually supports it. To make cost comparisons credible, report both matched achieved false-alarm behavior and matched acquisition budget.

### Selection policy is not the whole detector

C065 must evaluate the pair (acquisition policy, evidence update rule), not an acquisition policy in isolation. A predictable scheduler does not repair an invalid score update. A valid e-process does not ensure exploration/coverage or good detection delay. The report must preserve these as separate components and identify whether a baseline controls:
- per-stream false alarms;
- fleet family-wise probability of any false declaration;
- FDR over simultaneous stream declarations;
- only an average ARL0;
- or only an empirical false-alert rate.

Reference: Halme & Koivunen (2026), *Multi-Stream Quickest Change Detection: Foundations and Recent Advances*, sections 2.1, 3.2 and 3.3. The review surveys cyclic and adaptive policies, sampling constraints, posterior/RMAB approaches, Chernoff-style action selection and multi-stream FDR distinctions.


## 13. Adaptive sampling and sequential-declaration guarantee classes

C065 must compare adaptive acquisition policies together with the *multiple-testing/error-control procedure* applied to their per-stream evidence. Do not collapse them into one “anytime-valid” label.

### A. e-value posterior sampling (e-PS) — direct adaptive-acquisition comparator

Lin, Ma, Ren & Wei (arXiv:2609.26651, 22 September 2026), **Sample-Efficient Multiple Testing with Adaptive Data Collection**, introduces e-PS. It uses empirical average log e-value increments to guide randomized selection of which hypothesis to sample and applies e-BH to form rejection sets. Under conditionally valid e-value increments it claims FDR control at arbitrary stopping times, nested rejection sets and high-probability sample-complexity bounds.

This is the closest direct external acquisition comparator for C065. It is not automatically the same objective as:
- C065's possible fixed-prior fleet FWER / probability-of-any-false-alarm process;
- SupFDR over a continuing family of asynchronous streams;
- the EOP criterion needed by finite-ARL quickest-detection methods.

Implement/compare e-PS faithfully from the paper; do not substitute generic Thompson sampling and call it e-PS. Its scheduler reward and per-stream increment semantics must be computed from past evidence only. Confirm that the selected stream's next e-value increment remains conditionally valid relative to the complete acquisition filtration, including the selected-stream event and previous streams' observations.

### B. Carefree e-BH / adjusted running maxima — asynchronous-evidence comparator

Reuse the existing [PR #9110](https://github.com/Luminous-Dynamics/symthaea/pull/9110) reproduction of Tavyrikov, Goeman & de Heide (EJS 2026). It already shows why applying ordinary e-BH to current values or naïve running maxima is not a carefree FDR-sup procedure under asynchronous evidence. The A1/A2 adjusted running-maximum constructions address the appropriate FDR-sup objective, with a possible power cost.

C065 should use the existing implementation and receipts; do not clone the adjusters. Keep:
- raw current-value e-BH as a mismatched/negative control where applicable;
- naïve running-max e-BH as an invalid negative control;
- A1/A2 adjusted-e-BH as FDR-sup comparators;
- weighted adjusted-e-Bonferroni as an anytime FWER comparator.

The PR #9110 all-null counterexample reported ordinary current-value e-BH near 4.78%, naïve running-max e-BH around 5.40%, and A1/A2 adjusted methods around 0.076% at nominal 5% for its specific constructed case. These numbers describe one counterexample, not universal performance or method rankings.

### C. Error over patience (EOP) — finite-ARL quickest-detection objective

Dandapanthula & Ramdas, *Multiple testing in multi-stream sequential change detection* (arXiv:2501.04130, revised 15 October 2026), identify a fundamental tension: under their general multi-stream setting, finite average run length to false alarm (ARL0) forces worst-case FDR/FWER/PFER/GER to be trivial. They introduce **error over patience (EOP)** and combine e-detectors (generalizing CUSUM/Shiryaev–Roberts) with e-BH/e-Bonferroni to control EOP at stopping times under broad within- and across-stream dependence. If finite ARL is relinquished, e-process-based rules can instead control ordinary worst-case Type-I metrics.

Therefore C065 must report separate operating tracks:

1. **Anytime-valid Type-I/FWER:** fixed-prior e-process fleet mixture and weighted per-stream Ville thresholds. This is CMAQ's strong-assurance lane; it may imply an infinite/no-false-alarm-termination ARL under the global null.
2. **FDR-sup:** Carefree A1/A2 adjusted e-processes plus e-BH; arbitrary dependence under the precise shared-filtration/adjuster theorem.
3. **Finite-ARL QCD:** e-detector + e-BH and e-detector + e-Bonferroni, reporting EOP, ARL0 and WADD/CADD under the exact e-detector assumptions.
4. **Adaptive acquisition FDR:** e-PS under conditionally valid per-sample e-value increments and its own FDR target.
5. **Single-arrival online FDR:** donation e-LOND from Xu, Fischer & Ramdas (UAI 2026), with its one-new-e-value-per-time information contract.
6. **Dynamic arrivals + repeated evidence:** dynamic e-closure / projective mergers from de Heide (2026), under future-extension coherence and the specific adjusted/time-monotone certificate assumptions.

Do not treat ARL0, EOP, fixed-horizon Type-I, FWER, FDR, SupFDR and FDR-at-arbitrary-stopping-time as interchangeable.

### D. Existing repository components to reuse

- #9110 / PR #9110 — Carey-free adjusted e-BH/A1/A2 counterexample and FWER distinction.
- #9171 — broad matched benchmark of online e-closure, compound e-values and 2026 baselines.
- #9812/#9813 — exact donation e-LOND and O(log t) verifier; one-arrival-only.
- #9196/#9777 — candidate projective SupFDR closures; still proof-gated and not a production guarantee.
- #9848 — history-dependent projective merger of parallel test supermartingales, with common-global-filtration requirement.
- #9894 — incremental process-valued compound donations for SupFDR.
- #9488 — resource-aware online decision utility/capacity under separate guarantee classes.

C065's work is a domain-specific adapter from C059/C063 per-stream conditional paired monitor receipts and existing acquisition policies into these assurance procedures. No parallel FDR/e-closure engine should be built here.

### E. Matched benchmark requirements

For each policy + declaration procedure pair, record:
- the exact hypothesis-arrival/stream-acquisition schedule;
- whether a stream is sampled repeatedly or contributes one e-value at first arrival;
- whether evidence for older hypotheses continues to evolve;
- the common global filtration and missing/late observation semantics;
- target error criterion (FWER, FDR, SupFDR, EOP, ARL0 or fixed-horizon Type-I);
- whether the guarantee is finite-sample, time-uniform, arbitrary-dependence or model-dependent;
- achieved error, power/TPR, missed-stream rate, declaration delay and acquisition budget.

Use the same generated sensor/source traces and fixed seeds across compatible policies. Where objectives are incompatible, maintain separate leaderboards rather than creating one false ranking.


## 14. Matched-source, unequal-observation replay contract

The benchmark must distinguish three evidence identities:

1. **Common source stream** — the full source path available before any arm-specific acquisition or early stopping. Its digest is fixed across all policies, alpha settings and horizons for one scenario/replicate.
2. **Consumed observation set** — the actual measurements each policy acquired and delivered to its detector. This digest is policy-dependent and may differ across adaptive policies.
3. **Acquisition-decision trace** — the chronological selection/action receipts, including pre-observation context, selected stream/sensor, RNG/policy state, selection probability where applicable, availability, timestamp, cost and termination reason.

The matched comparison is therefore **same source, not same sampled observations**. Requiring the consumed-data digest to match would erase the treatment being studied. Conversely, using only one seed/replicate ID without verifying the common source digest can hide arm-specific generator drift.

C063's run-plan/receipt validator now supports this distinction:
- `source_stream_sha256` must match across arms and across horizons for the same scenario/replicate;
- `observed_data_sha256` is retained per arm without an equality requirement;
- `acquisition_trace_sha256` is mandatory for fixed/adaptive acquisition, absent for full-stream mode;
- observations consumed, first alarm and explicit termination reason are reconciled separately.

For a selected stream, an acquisition trace should additionally preserve the previsible selection probability or deterministic selection rule, availability/missingness state, source-time index, arrival-time index, acquisition/action receipt and resource cost. The aggregate digest binds the exact trace bytes; it does not replace retaining the trace itself as a replayable artifact.

A policy with no acquisition opportunity may produce a zero-observation interrupted receipt. This is a valid outcome, not a silent omission; it must count against coverage, blind-interval, missed-event and resource objectives. It cannot contribute a fabricated e-factor for an unobserved response.


## 15. Resource measurement and Pareto comparison

C065 should use C063's `ResourceReceipt` rather than inventing another cost ledger. Every fixed/adaptive acquisition policy must supply sensor-observation and sensor-wakeup counts, plus its acquisition trace. The arm's resource-measurement configuration is pinned in the experiment manifest.

Report separately:
- setup, warm-up, live acquisition/detection and teardown wall time;
- CPU time, peak memory, ingested/transmitted bytes;
- sensor observations, wakeups and maximum blind interval;
- host energy and sensor energy with explicit meter provenance;
- algorithm-specific work counters and units (for example, router comparisons, KNN distance coordinates, kernel evaluations, policy decisions);
- unmeasured values as missing, never as zero.

Use a Pareto frontier over achieved error guarantee, delay/power, acquisition budget, energy, latency and memory. Hardware-metered energy, CPU/GPU counters and model-estimated energy are different evidence classes and must not be blended. Pin meter model, power boundary, sample cadence, calibration date, thermal state, instrumentation overhead and Nix/runtime digest. Publish raw resource traces and meter certificates.

The candidate wins only when it improves the registered operational objective at matched achieved error and matched acquisition/resource budget, without worsening worst-stream coverage or blind intervals. A lower sample count with unmeasured wakeups/energy is not a qualified energy saving.


## 16. Regime-specific quickest-detection benchmark matrix

C065 must report results by post-change structure rather than one aggregate rank. The 2026 QCD review describes the following regime-dependent tradeoffs:

| Change regime | Strong comparator families | C065 measurement |
|---|---|---|
| Very sparse affected streams | Xie–Siegmund/XS, Chan, OCD | WADD/CADD or restricted delay, exact affected-stream recall, samples per detected affected stream |
| Increasingly dense affected streams | James–Stein weighted CuSum | Delay and false-alarm behavior as affected fraction grows |
| Unknown/variable sparsity | ML-weighted CuSum, GLR | Stability across affected-stream fractions and model mismatch |
| Independent streams, low compute budget | SUM-CuSum | Local compute/communication, first-order delay and its weaker second-order property |
| One sensor can be read at a time (L=1) | CuSum scan-until-reset-or-alarm / cyclic scan | Blind interval, worst-stream delay, fairness/starvation and ARL0 |
| Cross-stream dependence changes | Joint likelihood/factor or dependence-aware methods | Change detection when all univariate marginals are unchanged |

These are candidate comparators under their published assumptions. For example, SUM-CuSum's reviewed first-order optimality is for independent streams and does not make it a joint-dependence detector. Sparse-specialized algorithms should not be penalized for being specialized when the alternative truly is sparse, but their computational cost and sensitivity to misspecified affected-set assumptions must be shown.

Preregister affected-stream fractions at least {0.5%, 1%, 5%, 10%, 25%, 50%, 100%}, plus correlated/common-cause groups. Include the same family with heterogeneous effect sizes and different change-time offsets. Report one leaderboard per guarantee class and one Pareto frontier per budget regime.

## 17. Event-level robustness perturbation protocol

Adopt the 2026 IoT event-detection benchmark's stressor categories in addition to the statistical null grid:
- calibrated sensor dropout (including contiguous outages);
- linear drift and log-scale drift;
- additive sensor noise;
- event-window shifts and delayed labels;
- sensor zeroing/masking and channel removal;
- long events, fragmented events and multiple overlapping event intervals.

Evaluate at the event level: first-alarm delay, missed-event rate, duplicate/fragmented alerts, duration-weighted alert burden and per-channel localization. Point-adjustment shortcuts are prohibited. Keep the exact-null/e-process validation separate from labelled event recall: the event benchmark tests external robustness, not the conditional paired-null theorem.

### Evidence-grounded interpretation

The reviewed QCD literature reports that sparse-change detectors (XS/Chan/OCD) can lead in sparse regimes, while James–Stein weighted CuSum becomes more competitive as changes become dense; ML-weighted CuSum and GLR are more stable across sparsity. It also describes SUM-CuSum as a simpler first-order asymptotic option for independent streams, and sample-until-reset-or-alarm scanning under single-stream acquisition constraints.

A 2026 event-level IoT benchmark tests 14 representative models on SWaT/WADI/SMD/SKAB/TEP and two industrial telemetry sources under dropout, linear/log drift, additive noise and window shift. It finds no universal winner and substantial model-specific fragility. C065 should reproduce this evaluation discipline rather than claiming that one model is best over all industrial conditions.

References:
- Halme & Koivunen (18 May 2026), [Multi-Stream Quickest Change Detection: Foundations and Recent Advances](https://www.mdpi.com/1099-4300/28/5/566), especially sections on high-dimensional methods and adaptive sampling.
- Zhevnenko et al. (17 February 2026), [Benchmarking IoT Time-Series AD with Event-Level Augmentations](https://arxiv.org/abs/2602.15457).


## 18. Non-anticipativity and evaluator-channel threat model

C065 must compose with [#12567 information-channel integrity](https://github.com/Luminous-Dynamics/symthaea/issues/12567): selection decisions are functions only of the authorized pre-acquisition transcript, not hidden labels, evaluator state, array order, deterministic seeds, future arrivals or incidental scheduler metadata. For candidate/evaluator process separation and sealed-oracle receipts, reuse [#9437 EVAL-ORACLE-001](https://github.com/Luminous-Dynamics/symthaea/issues/9437). For score-gaming attacks such as early stopping, route truncation, censoring and rare-group sacrifice, reuse [#10278 SAM-METRIC-REDTEAM-001](https://github.com/Luminous-Dynamics/symthaea/issues/10278).

A correct e-process does not repair an information leak in the selector. A correctly hashed acquisition trace does not prove the candidate was unable to access hidden evaluator data. These are separate interface/security obligations and need their own negative controls under the actual process/OS boundary.
