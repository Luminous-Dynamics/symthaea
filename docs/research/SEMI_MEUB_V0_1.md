# SEMI-BENCH-001 — Manufacturing Evidence Uncertainty Budget (MEUB) v0.1

**Issue:** [#14361](https://github.com/Luminous-Dynamics/symthaea/issues/14361)  
**Branch:** `research/semi-meub-v0.1`  
**Status:** research protocol / design baseline; no implementation or standards-conformance claim.

## 1. Thesis

A manufacturing decision should carry a reconstructable *uncertainty structure*, not a scalar confidence value.

The uncertainty of a reported measurand may arise from reference standards, calibration, repeatability, reproducibility, instrument effects, environment, sensor observability, VM model error, selection, sampling and transfer. These components can share physical causes or data lineage. Their dependence is part of the evidence.

The MEUB contract connects existing qualification and model-lineage receipts to a decision-risk envelope. It does not replace the authorities that qualify calibration records, measurements, labels, models, selection receipts or decision-requalification events.

## 2. Why independence is a dangerous default

Consider two gauges:

```text
y1 = theta + b + e1
y2 = theta + b + e2
```

where `b` is a shared reference-standard offset, and `e1` and `e2` are independent gauge-specific errors. For equal-variance gauge errors, the average has:

```text
Var((y1+y2)/2) = Var(b) + Var(e)/2
```

Treating the two total errors as independent instead gives:

```text
Var_naive = (Var(b) + Var(e))/2
```

The naive result incorrectly divides the shared reference contribution by two. Agreement between the gauges does not remove their common reference bias.

The same structure appears when a VM prediction and a physical-metrology result share raw sensor channels, an upstream calibration, a feature transform or a process-state estimate. Model agreement is not independent corroboration unless the dependency contract supports that conclusion.

## 2.1 Frozen analytic known-answer fixture

The machine-readable fixture is [SEMI_MEUB_KNOWN_ANSWERS_V0_1.json](SEMI_MEUB_KNOWN_ANSWERS_V0_1.json). It uses two gauges with independent gauge-specific repeatability variances of 1 nm², but a shared reference-standard offset with variance 4 nm².

For the mean of the two readings:

```text
Var(mean) = Var(shared reference) + Var(mean of independent gauge errors)
          = 4 + (1/4 × 1) + (1/4 × 1)
          = 4.5 nm²
u(mean) = sqrt(4.5) = 2.1213203436 nm
```

The naive independent-gauge calculation divides the entire gauge variance, including the shared reference contribution, by two and obtains 2.5 nm² (1.5811388301 nm). It understates standard uncertainty by 25.4644%. This is a synthetic analytical known answer, not a measured instrument result.

## 3. Non-goals and reuse boundaries

MEUB is not:
- a new VM predictor, sampling optimizer, drift detector, calibration registry or generic provenance graph;
- another generic covariance/active-experiment-design engine;
- a replacement for operational-risk `alpha` or statistical-certification `delta` allocation;
- an uncertainty certificate or assertion that source signatures/digests authenticate a physical issuer;
- an equipment, APC/R2R, wafer-release or recipe-write authority.

Reuse:
- #13356 for MSA evidence;
- #13382 and #13411 for calibration qualification and bitemporal impact;
- #12165/#12175 for generic dependency-scoped decision requalification;
- #13467/#13461/#13465 for label qualification and consumed-snapshot lineage;
- #13328/#13387 for physical-metrology acquisition and two-stage selection;
- #13478/#14196 for streaming update and revocation lineage;
- #14142/#14148 for common acquisition, feedback and independent population-audit traces;
- #14167/#14198 for delayed conformal and capacity-aware risk-control comparators;
- #13881/#13882 for generic bounded full-covariance design algebra, where directly applicable;
- #10066 for the distinction between physical uncertainty and risk-guarantee budgets.

## 4. Data model

### 4.1 Measurand contract

A measurand contract identifies:
- stable measurand ID and revision;
- physical quantity and unit;
- measurement method and revision;
- operating range and validity domain;
- material, process, tool/chamber and product context;
- specification limits, tolerance and decision-rule identity;
- target population and time horizon.

All conversions are explicit, dimensionally checked and versioned. A numerically equal value with a different unit, method or measurand is not interchangeable.

### 4.2 Primitive uncertainty source

A primitive source carries:
- source ID and source category;
- source evidence receipt references and digests;
- distribution/support kind and parameters, or an explicit unknown state;
- units, range, valid-time interval and knowledge-time interval;
- common-cause, common-reference and shared-data lineage IDs;
- estimation method, data/sample count and uncertainty of fitted parameters, when known;
- source owner/authority reference from the existing qualification layer.

Distribution kinds for the first protocol: bounded interval, normal, empirical samples, discrete distribution, and finite scenario set. Unsupported or incomplete representations remain unknown; they are not silently approximated as normal.

### 4.3 Dependence contract

Dependence is represented through one of:
1. shared latent source(s) with explicit loading/transformation;
2. a full covariance block over an exact ordered variable manifest;
3. an explicit, separately evidenced independence statement;
4. an uncertainty set over admissible dependence structures.

A covariance block binds variable order, units, estimation method, sample basis, effective scope, source digests and matrix digest. Validation rejects non-finite entries, asymmetry beyond a declared numeric tolerance, and matrices that are not positive semidefinite within a declared tolerance.

Distinct source IDs do not prove independence. A covariance matrix estimated from finite samples has its own estimation uncertainty; the matrix is not treated as exact merely because it is positive semidefinite.

When dependence is unknown, the evaluator must either return a declared conservative envelope over an explicit admissible set or return `INDETERMINATE`. The zero-covariance model is not an admissible implicit fallback.

### 4.4 Measurement-model graph

A directed, acyclic, versioned graph maps primitive sources into reported measurands. Each transform declares:
- function/model identity and digest;
- input/output measurands and units;
- parameter-source references;
- mathematical domain and differentiability/regularity requirements;
- numerical implementation/version;
- validity scope and evidence dependencies.

Propagation modes are never interchangeable labels:
- first-order/linearized propagation;
- exact full-covariance linear-Gaussian propagation;
- seeded Monte Carlo propagation with shared latent draws;
- interval or finite-scenario propagation.

Monte Carlo traces bind the seed, sampler/version, draw count, source-to-draw mapping and convergence diagnostics. A Monte Carlo point estimate does not by itself establish a tail guarantee.

### 4.5 Budget report

A budget report contains:
- ordered primitive-source manifest;
- dependency and transform graph digests;
- output measurand(s), units and joint covariance/distribution or conservative envelope;
- component contributions with method and units;
- propagation algorithm and version;
- numeric validation and convergence diagnostics;
- dominant contributions and sensitivity analysis;
- evidence frontier, qualification receipts and currentness state;
- canonical report digest.

Do not reduce the report to a single "confidence" field. A UI may display a summary, but the machine-readable report must retain the component and dependence structure.

### 4.6 Decision-risk envelope

The decision envelope binds:
- exact measurand and budget report;
- specification/tolerance and version;
- decision rule and guard-band policy;
- false-accept and false-reject consequence/loss definitions;
- target population, horizon and conditioning scope;
- declared acceptable risk limits and method assumptions;
- current evidence and authority references.

Disposition is one of `SUPPORTED`, `NOT_SUPPORTED`, or `INDETERMINATE`. It is a decision-support claim, not an actuation permission.

## 5. Temporal currentness

Every decision has two separately replayable views:

- `AS_ISSUED(K0)`: reconstruct from only the events/evidence legitimately known at the original knowledge frontier. This record is immutable.
- `CURRENT(K1)`: re-evaluate with all owner-qualified evidence admitted by the later frontier, preserving effective time separately from observed/knowledge time.

Late calibration revocation, reference correction, method change, model invalidation or label revision creates a new impact/requalification receipt. It must not rewrite the historical decision, but it must prevent stale evidence from supporting a new decision.

Unknown issuer authority, incomplete event inventory, ambiguous scope, stale lineage, incompatible clocks or missing dependence evidence must not yield `CURRENTLY_SUPPORTED`.

The MEUB evaluator consumes existing bitemporal/qualification receipts. It does not create a parallel event service, trust registry or revocation authority.

## 6. V0.1 implementation slice

Keep the first executable slice deliberately narrow:

1. Standard-library Rust types for measurands, primitive sources, shared latent causes, covariance blocks, linear transforms, report and decision envelope.
2. Exact linear second-moment propagation for one output using full covariance, with dimensional validation (implemented as the scalar reference kernel in #14366).
3. Joint multi-output propagation using Sigma_y = A * Sigma_x * transpose(A), preserving off-diagonal measurand covariance (implemented as a follow-on in #14386; same-unit v0.1 contract).
4. Shared-reference scalar and joint two-gauge examples as frozen known-answer fixtures.
5. Independent closed-form oracles and negative controls for naive independence, variable-order substitution, non-PSD covariance, unit mismatch and source-digest substitution.
6. Bitemporal currentness adapter that consumes—not reimplements—the existing calibration/decision requalification receipts.
7. Deterministic serialization/digest contract and read-only replay.
8. First-order nonlinear and Monte Carlo modes remain later increments, after their assumptions and oracle fixtures are reviewed.

No external crate or production dependency is required for the first reference evaluator. Do not claim compilation until the exact-head Rust workflow passes.

## 7. Benchmark matrix

### 7.1 Mathematical correctness

Compare:
- independent root-sum-square baseline;
- diagonal covariance;
- full covariance;
- shared-latent common-cause model;
- first-order propagation;
- Monte Carlo with shared random variables;
- conservative interval/scenario envelope.

Cases include positive/negative correlation, common reference bias, shared environment, shared sensor data, nonlinear transformations, heteroscedastic errors, non-Gaussian tails, and covariance-estimation uncertainty.

Metrics: absolute/relative numerical error against analytic or high-precision independent answers; interval coverage on seeded known-truth simulations; PSD/domain rejection; runtime and memory by dimension; sensitivity contribution stability.

### 7.2 Evidence integrity and time

Challenge:
- calibration revocation effective before a measurement but observed after K0;
- revocation outside the measurement's actual scope;
- certificate supersession, correction and reinstatement;
- shared-reference invalidation affecting all and only its descendants;
- stale/missing issuer and incomplete event inventory;
- unit, method, measurand or variable-order substitution;
- incomplete/asymmetric/non-PSD covariance;
- clock mismatch and late evidence;
- duplicate labels and shared raw VM/physical sensor inputs.

Metrics: historical K0 reconstruction, current K1 correctness, false-current rate, false-invalidation rate, dependency-closure precision/recall, and deterministic replay.

### 7.3 Decision utility

At matched physical-metrology budget, report:
- false-accept / escape risk;
- false-reject / false-hold risk;
- decision regret and decision reversals after requalification;
- abstention/indeterminate rate;
- interval/envelope width;
- physical measurements and cost;
- selected-subset and full-population risk separately;
- independent randomized-audit estimate and confidence interval.

Do not use prediction MAE as a substitute for decision-risk evaluation. Do not infer population-wide risk from selectively measured wafers.

## 8. External comparator plan

- **Han et al. (2025), OGP dynamic sampling:** public CMP dataset and uncertainty-aware measurement selection. Use as the public sampling baseline; the dataset does not provide a complete calibration/MSA/traceability chain.
- **GRAPE (2026):** reproduce official streaming protocol and chronological splits separately from delayed-label/evidence-gated variants.
- **GFA-VM+ (2026):** matched target-label budget and task-specific cross-machine/process/fab transfer; never pool nm and doping-unit errors.
- **Bertelson et al. (2026):** industrial dynamic VM with uncertainty-aware physical selection and model adaptation on 114,774 wafers from a 300 mm plasma-etch fab. This is an industrial comparator, not a locally available head-to-head dataset.
- **ASMC 2026 cloud VM lifecycle:** one year of multiple dry-etch process data in an HVM memory fab; compare operations/lifecycle practice, not a single predictive score.
- **NIST TIDAL:** map integration, human-team authority, data contextualization and digital-twin VVUQ touchpoints; do not claim endorsement or conformance.

The aim is not to beat each paper on a different dataset. The comparison is a multi-axis tournament: prediction at matched data/budget, uncertainty calibration, decision loss, transfer, physical measurement cost, evidence freshness and auditability.

## 9. Standards alignment (not certification)

Use the concepts in:
- JCGM 100 and 101 for measurement uncertainty and propagation;
- JCGM 102 for multiple output quantities;
- JCGM 106 for uncertainty-aware conformity assessment;
- JCGM GUM-6 for measurement-model development;
- ISO 5725-1:2023 and ISO 5725-2:2025 for trueness, precision, repeatability and reproducibility.

The 2026 JCGM 100 amendment on nonlinearity in measurement models should be considered when nonlinear propagation is implemented. These are design references only; no formal standards-conformance claim is made.

## 10. Acceptance gates

- 100% correct frozen analytic known answers within preregistered numeric tolerances.
- 100% invalid unit, malformed covariance, unsupported domain and stale/mismatched lineage rejection.
- 100% of shared-cause cases preserve the common dependency.
- 100% unknown-dependence cases return a justified conservative envelope or `INDETERMINATE`.
- 0 false `CURRENTLY_SUPPORTED` outcomes in the adversarial corpus.
- 100% immutability of K0 outputs after K1 event mutation.
- Report false invalidation and abstention separately; reject blanket abstention as a strategy.
- Exact-head formatting, tests, strict Clippy and independent oracle must pass before the Rust slice is described as validated.

## 11. Research references

- [Han et al. (2025), DOI 10.1109/TSM.2025.3531920](https://doi.org/10.1109/TSM.2025.3531920)
- [Bertelson et al. (2026), DOI 10.1109/TSM.2026.3709162](https://doi.org/10.1109/TSM.2026.3709162)
- [GFA-VM+ (2026), DOI 10.1109/OJIES.2026.3748865](https://doi.org/10.1109/OJIES.2026.3748865)
- [ASMC 2026 cloud VM lifecycle, DOI 10.1109/ASMC69324.2026.11551271](https://doi.org/10.1109/ASMC69324.2026.11551271)
- [NIST Super Intelligence for Manufacturing / TIDAL](https://www.nist.gov/programs-projects/super-intelligence-si-manufacturing)
- [BIPM/JCGM Guides in Metrology](https://www.bipm.org/en/web/guest/publications/guides)
