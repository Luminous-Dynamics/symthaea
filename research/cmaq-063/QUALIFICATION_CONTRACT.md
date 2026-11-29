# CMAQ-063 — Unified manifest-driven qualification contract

Status: **design/preregistration contract**. This document does not claim that any current method is statistically qualified, SOTA, or production-ready. It composes the existing CMAQ work; it does not replace it.

## 1. Objective

Make every comparator answer the same registered question on the same observations, then report statistical validity, finite-sample behavior, compute, memory, and operational behavior in one reproducible evidence bundle.

The primary estimand is **useful detection capability per unit of measured resource cost under one fixed, auditable anytime false-alarm budget**. No scalar score may trade away a null-guarantee violation.

The primary null remains direct conditional paired equality:

```
Law(X_t | F_(t-1), Z_t) = Law(Y_t | F_(t-1), Z_t)
```

where the covariate Z_t is available before the response pair and F_(t-1) includes all prior observations, policy state, optimizer state, selected actions, RNG state, monitor decisions and evidence commits.

## 2. Canonical components — reuse, do not fork

- C059 (#14207 / PR #14208): stream generator, seed schedule, SCPT reference, exact binomial intervals, paired metrics and raw outcomes.
- C060 (#14209 / PR #14210): predictable one-expert selection and sparse selected-subsequence state.
- C061 (#14211 / PR #14254): bounded previsible encoder, to be integrated with a typed parent evidence receipt.
- C062 (#14253 / PR #14255): fixed-prior localized context tree and one global mixture.
- C054/C055/C057/C058: fixed family, full-reset comparator, predictable full-information adaptation and capital-only renewal.
- C053/C056: compositional risk budget and typed null contract.

C063 must not add a second null-manifest format, PRNG, alpha allocator, SCPT implementation, or restart oracle.

## 3. Frozen experiment manifest

The manifest is immutable before confirmatory streams are generated. It binds:

1. **Protocol:** null definition, filtration timeline, covariate availability, response-pair semantics, valid dependence assumptions and registered negative controls.
2. **Grid:** every arm, scenario, horizon, nominal alpha, replicate count, change point and primary contrast. No result-driven cell removal or sample-size expansion.
3. **Generator:** scenario configuration, generator implementation/version, PRNG algorithm/version, experiment/scenario/replicate seed derivation and stream digest.
4. **Arm identity:** exact source commit, dependency lockfile digest, method/configuration, feature-map/checkpoint digests, prior weights, selector seed/policy, training/calibration split and restart semantics.
5. **Metrics:** versioned outcome definitions, independence unit, quantile convention, treatment of early alarms/misses, resource counters and multiplicity procedure.
6. **Artifacts:** raw-result schema, aggregate schema, receipt/digest rules and expected output inventory.

The canonical manifest encoding must be deterministic and versioned. Its digest is computed over the canonical manifest payload excluding the digest field itself. Every raw row references the manifest digest and exact arm/configuration digest.

For a synthetic paired replicate, stream identity is keyed by (experiment, scenario, replicate), never by algorithm arm. Every arm must consume the same stream digest. For real observations, the resampling and uncertainty unit is the source/common-cause block; time points, windows or records within one block must not be treated as independent replicates.

The validator fails closed on missing cells, duplicate IDs, duplicate arms, changed stream digests, incomplete raw outcomes, unsupported null contracts or a code/configuration digest mismatch.

## 4. Primary comparison table

Same-null primary comparators:

| Arm | Role | Required labeling |
|---|---|---|
| C054 | Fixed kernel-family mixture | Fixed inventory and prior |
| C055 | Full policy + capital reset | Full reset; correctness comparator |
| C057 | Predictable full-information adaptation | Evaluates/updates all registered experts |
| C058 | Capital-only renewal | Shared predictable policy state; not a full reset |
| C060 | Predictable sparse selection | One selected expert; bandit-feedback state |
| C062 | Localized context tree | Fixed prior over registered local processes |
| C061 | Learned predictable representation | Include only after parent evidence transaction integration |
| SCPT | Direct conditional paired baseline | Faithful past-only KNN/betting procedure; separately label fixed external bandwidth and first-50 warm-up variant |

The best fixed expert selected with hindsight is an oracle diagnostic, never an online alpha-valid competitor.

Adjacent-task protocols are reported separately:
- NeurIPS 2025 Online RFF-MMD: online unconditional two-sample change detection.
- ICML 2026 SKCI: conditional independence testing, not direct paired conditional-distribution equality.
- ICML 2026 anytime-valid kernel-family procedures: include only after checking the exact null and filtration.
- Operational monitoring systems: fixed-window KS/PSI/JS, MMD, PCA/reconstruction drift, ADWIN/Page-Hinkley, and model-performance/label-delay monitoring.

Do not collapse adjacent tasks into one leaderboard or imply that an operational platform offers an anytime-valid guarantee unless the method contract supports that claim.

## 5. Exact inferential requirements

### Null calibration

For every preregistered arm × valid-null scenario × horizon × alpha cell:
- false alarms / independent full-horizon replicates;
- two-sided exact Clopper–Pearson interval;
- one-sided simultaneous upper bound over the complete frozen null-cell family;
- explicit source/common-cause block identity for real data.

Keep pointwise intervals distinct from the familywise bound. A Monte Carlo calibration screen is not the mathematical proof of the e-process assumptions; the proof is not a substitute for finite-sample implementation checks.

### Detection and paired contrasts

- Unconditional power includes every registered alternative replicate in its denominator.
- An alarm at or before the registered change point is an early alarm, not a detection.
- A miss or early alarm contributes restricted delay H+1.
- Report restricted mean and p50/p90/p95; do not publish complete-case delay alone.
- Pair arm differences on identical replicates/blocks.
- Predeclare a small primary contrast family. Use a simultaneous paired method (e.g. a preregistered max-statistic bootstrap or conservative Bonferroni intervals) for superiority claims. Per-scenario percentile bootstrap intervals without multiplicity adjustment are exploratory.
- Report each null and alternative family separately, plus the worst-family result. Pooled metrics are supplementary only.

The bootstrap unit must be the independent replicate or source/common-cause block, not a step or overlapping segment.

## 6. Compute and memory accounting

The harness must distinguish mathematical operation counters from measured wall-clock behavior. Every procedure emits the counters it can authoritatively count; the report records unavailable counters as unavailable, never zero.

Required counters:
- response and covariate feature-coordinate evaluations;
- response-kernel evaluations;
- KNN distance-coordinate evaluations and distance comparisons/sort comparisons;
- context-tree router membership tests;
- segment-tree leaves/ancestors changed;
- expert-selection probability/RNG/weight-update work;
- representation inference, training and parameter-update work;
- bytes allocated/read/written where measurable;
- peak resident memory, persistent state growth and model/manifest storage;
- p50/p99 per-update latency under full-horizon valid-null operation;
- p50/p99 live-to-alarm latency/work under alternatives.

Important known accounting seams at the current implementation:
- C059 SCPT `neighbors()` scans all prior covariates and sorts the complete distance vector. Its current explicit kernel counter does not count these KNN distance and sorting operations. Do not present that field as total SCPT compute.
- C062's segment-tree update is (O(d\log N)), but current child routing uses a linear `find` over siblings at each visited depth. Report router comparisons separately; do not claim whole point-location is (O(d\log N)) without an indexed router.
- C060's selected feature count is not total selector cost. Include RNG, probability-vector, log-weight and sparse-state maintenance.
- C061 must report encoding plus training/update cost; do not hide post-pair learning work.

Latency on an alternative may stop when the monitor alarms. That is a valid operational measure, but it must be labelled live-to-alarm. Sustained full-horizon per-update cost must also be measured on non-alarming valid-null streams.

## 7. Industry-facing evaluation

Industry monitoring products are useful comparators for operational coverage, alert workflow and maintenance burden, but their default task and guarantees may differ from CMAQ's primary null.

Use reproducible data and locked configurations. For each baseline document:
- threshold/window calibration data and whether labels are required;
- full monitoring horizon and actual false-alert rate;
- detection/alert delay and label-arrival delay;
- missingness, data-quality and model-performance coverage;
- alerts per asset/day, operator workload and alert stability;
- latency, memory, deployment complexity and integration requirements;
- whether a formal time-uniform guarantee exists, a fixed-holdout calibration exists, or the alert is heuristic.

The differentiator CMAQ seeks to prove is not merely that it emits more sophisticated metrics. It is that a single process can offer conditional paired monitoring, localized evidence, previsible adaptation, explicit resource allocation and independently replayable evidence receipts. Product parity and production readiness require additional integration and customer-workflow evaluation.

## 8. Confirmatory benchmark grid

Retain the C059 preregistration:
- horizons 128, 256, 512 and 1,024;
- alpha in {0.01, 0.05, 0.10};
- at least 10,000 independent full-horizon valid-null paths per primary cell;
- at least 5,000 alternative paths per primary cell;
- a precision-based, arm-independent rule for expansion up to 50,000 null paths, frozen before arm results;
- a 4,096-observation SCPT stress horizon, separately labelled.

Extend the alternative grid with:
- context dimension 10, 50, 100 and a high-dimensional stress cell;
- affected support 0.5%, 1%, 5%, 10%, 25%;
- axis-aligned, oblique, conjunction, smooth-bump, narrow-manifold and moving support;
- conditional location, scale, tail, multimodality and equal-marginal pairing shifts;
- abrupt, gradual, temporary, periodic, oscillating, high-/low-frequency, delayed and repeated on/off changes;
- partition-boundary and finite-feature blind-spot alternatives.

Valid nulls include predictable covariate drift, heteroskedasticity and declared serial/common-cause dependence that preserve conditional paired equality. Current-pair feature/selector leakage, non-previsible action choice, replay, duplicate IDs, unbounded features and post-hoc threshold/prior changes are integrity negative controls, not ordinary valid-null cells.

## 9. Prospective performance gates

These are targets, not current results:

1. No simultaneous null-family upper-bound violation at the preregistered level.
2. At least 20% lower restricted mean delay on three preregistered sparse/local alternatives versus the designated global and SCPT comparators, at matched alpha.
3. No more than 2 percentage points of worst-family power loss against the full-information comparator when claiming a compute reduction.
4. At least 4× fewer feature-map evaluations for C060-style sparse allocation versus full-information C057/C058 on the registered compute-constrained cells.
5. No hidden regression on high-frequency, temporary, late, rare-context or boundary-adversarial alternatives.
6. All claims supported by paired uncertainty intervals and independently inspected raw artifacts.

The primary decision object is the **power-versus-resource Pareto frontier subject to the same statistical guarantee**. A faster method outside the false-alarm constraint is disqualified, not assigned a lower composite score.

## 10. Validation layers and stop rules

Every execution is labelled exactly one of:
- **Smoke:** tests wiring and artifact generation only.
- **Deterministic correctness:** unit/property tests and exact-head compile/format/lint.
- **Empirical qualification tranche:** preregistered independent path counts and complete raw outputs.
- **Independent review:** manifest, proofs, code, counters, and artifacts checked separately.
- **Deployment evidence:** real source blocks, operational integration and locked live-monitor evaluation.

Queued, skipped, pending, cancelled or absent workflows are not passes. A missing artifact, incomplete cell, unexplained digest mismatch, null-bound breach or failed negative control blocks promotion. No weakening of the frozen manifest or acceptance gates after outcomes are visible.

## 11. Integration sequence

1. C059: correct the compute-accounting schema for SCPT KNN work; separate exploratory paired intervals from familywise confirmatory contrasts; add sustained null-latency reporting.
2. C060: export selection/action cost and RNG receipts into the common outcome schema; keep regret claims separate from power/delay.
3. C061: integrate typed pair/evidence receipts before adding its results to the primary table.
4. C062: export region-router comparison counts and generated property-test receipts.
5. C063: implement manifest validation, common arm adapters and report assembly only after the above contracts are stable.
6. C064: evaluate predictable multi-fidelity allocations as a distinct research strategy against C060/C062 and the full-information oracle.

## 12. Research references and protocol boundaries

- Zheng & Zhang (2026), *Sequential Conditional Paired-Sample Testing with Applications to Online Monitoring*, arXiv:2611.22886 — direct paired conditional-monitoring comparator.
- Kalinke & Gavioli-Akilagun (NeurIPS 2025), *Optimal Online Change Detection via Random Fourier Features* — important computational baseline for the separate unconditional online two-sample task.
- He & Sutherland (ICML 2026), *Sequential Kernel-based Conditional Independence Testing via Adaptive Betting* — relevant adaptive betting methods, different null.
- ICML 2026 Workshop, *Anytime-Valid Two-Sample Testing over Kernel Families* — relevant kernel-family mixture construction; null/filtration must be checked before any primary comparison.

This document is a preregistration and integration contract. It is not evidence that its targets have been met.


## 13. Quickest-detection and acquisition-cost sidecar

The primary CMAQ qualification remains an anytime-valid Type-I/false-alarm protocol under the direct conditional paired null. Quickest-change-detection (QCD) literature also commonly evaluates average run length to false alarm (ARL0) and worst-case/conditional average detection delay (e.g. Lorden WADD and Pollak CADD). These are important operational/statistical criteria but are **not interchangeable**:

- Fixed-horizon Type-I probability answers whether the probability of any false alarm by a registered horizon is at most alpha.
- ARL0 is the expected time to false alarm under no change.
- WADD/CADD characterize delay after a change under their stated model and filtration.
- False alerts per hour/event are operational rates and depend on exposure and eventization.

Where a baseline supports these quantities, report them in a sidecar with the exact assumptions and censoring conventions. Do not label ARL0 as a finite-horizon Type-I guarantee or claim that a calibrated ARL transfers to a different process.

For every acquisition-constrained baseline, additionally report:
- ASN0: expected number of observations acquired per time step under no change;
- ASN1 / post-change observations acquired before detection;
- total sensor-observations and wall-clock delay;
- maximum blind interval and worst-stream delay;
- communication/energy/acquisition spend and budget violations.

A candidate must be compared at both (a) matched achieved false-alarm behavior and (b) matched acquisition budget. A common nominal budget is not sufficient: achieved false-alarm rates and achieved acquisition may differ. Report the operating points and their uncertainty rather than collapsing them into a single ranking.

## 14. Real-source external-validity protocol

The real-data event track is separate from synthetic exact-null qualification.

Pinned candidate sources:
- SKAB v0.9: public multivariate water-circulation testbed traces with multiple sensor channels and collective-change labels. Use run IDs as independent split/resampling units; do not random-split rows or windows.
- Tennessee Eastman Process (TEP): pin one redistribution and a complete fault/run manifest; retain every registered fault scenario and hold out runs or time blocks.

Real labels support event recall, localization, lead time, false alerts per hour/run, operator burden and missingness coverage. They do not establish the direct conditional paired-equality null or independently prove anytime Type-I validity. Any construction of sensor pairs must explain their conditional pairing semantics rather than assuming colocated channels are exchangeable.

For industrial event evaluation, prohibit point adjustment that credits an alarm anywhere in a long anomalous segment as perfect detection. Report event-level recall, first-alarm delay, false-alert count, alert duration/fragmentation and missed-event cost with frozen thresholds and partitions.


## 15. Executable manifest validator — current implementation increment

The branch now contains `research/cmaq-063`, a Rust validator with:
- strict `CMAQ-063-MANIFEST-V1` deserialization (`deny_unknown_fields`);
- exact complete Cartesian-grid validation and duplicate/unknown-cell rejection;
- arm code SHA, dependency-lock, runtime-environment, policy and configuration digests;
- scenario generator-code, DGP/configuration and optional source-data manifest digests;
- exact rational alpha validation and confirmatory minimum independent-unit counts;
- source/common-cause-block digest requirements and arm-independent paired-stream seed contract;
- domain-separated SHA-256 of the complete manifest;
- deterministic negative tests and a minimal smoke fixture.

The lockfile, policy, runtime environment and scenario-configuration fields are required, not inferred from a label. The optional source-data manifest is included when a real-source adapter is used.

This validator is a declaration/consistency gate only. It cannot establish that the declared artifact was actually executed, that the data blocks are independent, or that a method's conditional e-process assumptions hold. Actual execution receipts must be reconciled against these declarations before results enter C063's report.


## 16. Multi-stream declaration guarantee registry

For any comparison that turns per-stream evidence into multiple declarations, the benchmark registry must include a separate `guarantee_class` and its exact assumptions. The following are distinct and must not share one leaderboard:

| Guarantee / objective | Meaning | Relevant CMAQ adapter |
|---|---|---|
| Anytime FWER / probability of any false alarm | Probability of ever rejecting any true stream null | Fixed-prior weighted adjusted-e-Bonferroni / Ville bounds |
| FDR at a fixed time or arbitrary stopping | Expected false discovery proportion at a specified stopping rule | e-BH / e-PS under conditional increment assumptions |
| SupFDR / FDR-sup | Expected supremum over time of FDP | Carefree A1/A2 adjusted-evidence procedures or proof-reviewed dynamic closure |
| EOP | Error relative to expected monitoring patience under finite-ARL procedures | e-detector + e-BH / e-Bonferroni |
| ARL0 | Expected time to a false alarm under no change | Conventional QCD operational metric; not a fixed-horizon Type-I bound |

Relevant reusable programmes:
- #9110: Carefree A1/A2 adjusted e-BH, naive running-max e-BH counterexample and FWER distinction.
- #9171: online e-closure and compound e-value matched benchmark.
- #9812/#9813: donation e-LOND with (O(\log t)) decisions under one newly arriving e-value per time step; not automatically repeated-evidence monitoring.
- #9196/#9777: candidate projective SupFDR closures, still proof-gated.
- #9848/#9894: evolving-evidence projective mergers and process-valued donations, with common-global-filtration and theorem obligations.
- C065: domain adapter connecting conditional paired stream-monitor receipts and acquisition schedules to these procedures; it must not reimplement the general engines.

Two external 2026 results materially affect this registry:
- e-PS (Lin, Ma, Ren & Wei, arXiv:2609.26651) selects hypotheses/sensors using past average log e-value increments and applies e-BH; under conditionally valid increments it targets FDR at arbitrary stopping. It is a direct adaptive-acquisition comparator, not automatically a SupFDR or FWER baseline.
- Dandapanthula & Ramdas (arXiv:2501.04130, revised October 2026) formulate EOP for finite-ARL multi-stream change detection and use e-detectors with e-BH/e-Bonferroni. Their result means C063 must never describe finite-ARL EOP as an anytime FWER guarantee.

The report must state the actual target and stopping rule for each arm. A per-stream e-process alone does not make a multi-stream FDR claim; a valid FDR method does not automatically give FWER; raw running maxima are not interchangeable with adjusted e-values; and one-arrival online donation methods cannot be applied to repeatedly updating old hypotheses without a new theorem.


## 17. Executable guarantee-class separation

The Rust manifest validator now requires a `guarantee_class` for every arm and rejects a manifest containing mixed classes. Supported classes are:
- `anytime_fwer`;
- `anytime_type_i`;
- `fixed_horizon_type_i`;
- `fdr`;
- `sup_fdr`;
- `eop`;
- `arl0_qcd`;
- `empirical_alert_rate`.

A confirmatory leaderboard is therefore restricted to one common error-control objective. The same detector may appear in multiple separately frozen manifests when it is evaluated under distinct declaration procedures, stopping rules or error criteria. The class is a declared contract, not proof that the method meets it; the report must still carry its theorem/protocol assumptions, stopping rule and achieved calibration.


## 18. Manifest-driven replicate plan

The validator now also streams a deterministic JSONL execution plan from the validated manifest. Each row binds the manifest digest, guarantee class, arm/source/dependency/runtime/policy/configuration digests, scenario generator/DGP/source digests, horizon/alpha, independent replicate/block index, and C059 V1 seed when the independent unit is a generated full-horizon replicate.

The plan writer:
- rejects manifests that fail validation;
- checks total planned rows with overflow protection and a hard 50-million-row ceiling;
- writes rows incrementally rather than materializing the confirmatory grid in memory;
- computes a domain-separated plan digest over the manifest identity and exact serialized rows;
- reports total rows and unique scenario/independent-unit keys;
- sets `stream_seed_sha256=null` for source/common-cause blocks rather than inventing generator seeds for external observations.

The plan is still only an execution schedule. A runner adapter must generate/retrieve each stream, verify its actual digest against the manifest/source-block receipt, execute the registered monitor, and emit output rows with the same identities. The smoke workflow uploads the plan and summary as artifacts but is not a qualification result.


## 19. Actual execution receipt contract

C063 now validates executed trials, not just the preregistered plan. A strict `CMAQ-063-EXECUTION-RECEIPT-V1` row binds:
- manifest and exact regenerated run-plan digest;
- experiment, arm, guarantee class and all exact arm code/lock/runtime/policy/configuration digests;
- scenario generator, DGP/configuration, external source and source-block manifest digests;
- horizon, alpha and replicate/block identity;
- exact C059 V1 seed for generated trials, or a source-block ID without an invented PRNG seed;
- digest of the exact input stream supplied to the arm;
- observations actually consumed, first alarm sequence, termination reason and output trace digest.

The receipt verifier enforces:
1. one receipt for every declared cell/replicate, with replicate IDs exactly `0..N-1`;
2. identical replicate counts across all arms and alpha levels for the same scenario/horizon;
3. one guarantee class per manifest, preventing FWER/FDR/SupFDR/EOP/ARL0 results from being silently ranked together;
4. exact runtime/artifact provenance reconciliation;
5. identical input-stream digest and independent-unit identity across all arms and alphas for the same scenario/horizon/replicate;
6. unique source/common-cause block identities across replicate indices;
7. exact seed parity and no fabricated PRNG seeds for external source blocks;
8. correct relation between first alarm, observations consumed and the declared execution end reason.

The `validate_receipts` CLI takes the manifest, the run-plan summary and execution-receipts JSONL. It recomputes the expected plan digest from the frozen manifest before examining receipts. The verifier currently supports at most 5,000,000 receipt rows in memory; the plan writer remains streaming to 50,000,000 rows. A later high-scale implementation should use external sorting or a deterministic per-cell streaming merge rather than removing the cap.

An internally valid receipt is not an independent hardware attestation or proof of data-source authenticity. Independent custody, runtime measurement, common-cause analysis and conditional e-factor review remain separate qualification obligations.


## 20. Adaptive acquisition: common source versus observed subset

C063 distinguishes the full source stream from the data actually consumed by a policy:

- The common `source_stream_sha256` is the digest of the full available stream before arm-specific acquisition or stopping. It must match across all arms, alpha levels and horizons for the same scenario/replicate.
- The `observed_data_sha256` binds the exact sample subset actually consumed. It is expected to differ between adaptive acquisition policies and must not be constrained to be equal.
- `acquisition_trace_sha256` binds selection decisions/action receipts. It is mandatory when `acquisition_mode=fixed_schedule` or `adaptive_sampling`; it must be absent for `full_stream`.

This creates the correct matched-source, unequal-observation comparison for C065. The policy pair (acquisition schedule, evidence update) is compared on the same underlying source path, while sensor selection is allowed to differ. Report sample count, coverage, blind intervals, acquisition cost, detection time and output trace independently.

An interruption before the first sample is a legitimate execution with zero consumed observations when its end reason is `acquisition_unavailable`, `resource_budget_stopped` or `policy_quarantined`. A horizon-complete or alarm-stopped run must have consumed at least one observation. The first alarm sequence is bounded by the consumed observation count. `alarm_stopped` requires the first alarm to be the final consumed observation; continuing after first declaration is allowed for multi-declaration methods and is recorded with another end reason.

The common source digest is checked across horizons, arms and alpha levels, not only within a single cell. The observed-data digest is deliberately not compared across arms.


### Global source-block independence keys

For `source_common_cause_block` designs, the independent-unit key is the pinned source-data manifest + source-block manifest + replicate/block index. It is not scenario ID + replicate ID. If several scenario definitions reuse the same physical source blocks, the plan and receipt summary count each block only once. The receipt validator requires the same canonical block ID for the same global source key and rejects a block ID reused for different replicate indices. Generated full-horizon streams continue to use scenario ID + replicate ID because their seed includes the scenario ID.

This prevents multi-scenario variants, repeated windows or alternate labels from inflating the nominal independent sample size.


## Resource receipts and SOTA comparison

Each arm pins `resource_measurement_config_sha256`; every execution receipt carries the same digest and a strict `ResourceReceipt`. The resource receipt separates:
- setup, warm-up, live and teardown wall time;
- optional CPU time, peak memory, bytes ingested and transmitted;
- optional sensor observations and wakeups;
- optional host energy and sensor energy, each paired with an explicit measurement method (`cpu_rapl`, `gpu_nvml`, `external_power_meter`, or `estimated_model`);
- named algorithm-specific work counters with explicit units (e.g. feature coordinates, kernel evaluations, KNN distance coordinates, sort comparisons, policy decisions).

Missing telemetry remains `None`, not measured zero. An energy number without its measurement method is rejected. Estimated energy remains explicitly identified as model-estimated and must not be pooled with hardware-metered energy without a separate label. Fixed/adaptive acquisition requires sensor observation and wakeup counters.

### Fair SOTA comparison protocol

Do not rank methods on a single accuracy, delay or FLOP figure. Report a Pareto surface over:
- achieved statistical error objective and its confidence bound (FWER, FDR, SupFDR, EOP, ARL0 or fixed-horizon Type-I — one declared class per leaderboard);
- event recall/power and restricted/worst-group detection delay;
- live and end-to-end latency (including setup/warm-up as a separate column);
- CPU time, peak memory, algorithm work counters and bytes;
- sensor observations, wakeups, maximum blind interval and measured energy;
- provenance completeness and replayability.

For QCD baselines, preserve each published objective: ARL0-constrained WADD/CADD is not silently scored as anytime FWER. For adaptive acquisition, compare at both matched achieved false-alarm behavior and matched sensor/resource budget. Compare the policy + evidence update pair, not just the scheduler. Where a baseline cannot support a requested guarantee, mark it incompatible rather than relabelling its empirical alert rate.

The resource receipt validates internal structure and provenance, not meter calibration or hardware truth. The resource configuration digest must bind meter model, sampling interval, calibration date, power boundary, inclusion/exclusion rules, runtime instrumentation and overhead protocol. Publish raw telemetry and meter certificates alongside aggregate results.


### Deterministic resource distributions

`validate_receipts` now emits per-arm resource distributions in its JSON summary. For each arm it reports measured/missing counts and nearest-rank p50/p95/p99/max for total wall time, live wall time, CPU time, peak memory, bytes ingested/transmitted, sensor observations and wakeups. Named work counters are grouped by name/unit and summarized the same way.

Host and sensor energy are summarized separately for each declared meter method. The method-specific missing count includes runs that used another meter method or did not report energy; it must not be read as “the hardware consumed zero.” Never merge CPU RAPL, GPU NVML, external meter and estimated-model distributions into one scalar. The arm-level resource configuration digest binds the declared instrumentation setup.

This is a distributional reporting layer, not a physical-energy certification: the raw telemetry, meter calibration/provenance and instrumentation-overhead evidence still need to accompany any claimed energy improvement.


## 21. Adversarial benchmark-integrity composition

C063 is the statistical run-plan/receipt reconciler. It is not a complete evaluator security boundary and must compose with existing integrity owners:

- [#10278 SAM-METRIC-REDTEAM-001](https://github.com/Luminous-Dynamics/symthaea/issues/10278) owns adversarial score gaming: early termination, route truncation, immobilization, crawl-speed, easy-case selection, rare-family sacrifice, telemetry suppression, censoring and replay inflation.
- [#12567 information-channel integrity](https://github.com/Luminous-Dynamics/symthaea/issues/12567) owns candidate-visible transcript invariance, non-anticipativity, metadata/ordering/seed side channels, delayed and duplicated observations, and evaluator-only information.
- [#9437 EVAL-ORACLE-001](https://github.com/Luminous-Dynamics/symthaea/issues/9437) owns process/OS separation of candidate and evaluator, oracle confidentiality, signed receipts and replay resistance.
- [#14304 DISCOVERY-ASSURANCE-001](https://github.com/Luminous-Dynamics/symthaea/issues/14304) owns the end-to-end independently verified scientific discovery outcome; C063 contributes the matched qualification and provenance layer, not a second discovery workflow.

C063's own deterministic mutation suite validates its declared boundary: changed manifest/runtime/lock/policy, unknown/duplicate/missing receipts, seed drift, source-stream mismatch, source-block aliasing, incomplete replicates, invalid alarm/termination semantics, resource provenance failures and adaptive acquisition trace omission. Passing these tests proves only that this validator catches the named synthetic mutations.

C063 cannot establish that a process could not read evaluator secrets, that a measurement meter reported truthful physical energy, that a candidate did not exploit an unmodelled side channel, or that a benchmark score cannot be gamed outside the listed fixtures. Those claims require the relevant owner’s process-isolated tests and threat model. Do not present schema validation as secure evaluation.
