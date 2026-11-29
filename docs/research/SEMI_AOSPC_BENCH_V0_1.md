# AOSPC-BENCH-001 — Adaptive-Observation SPC v0.1

**Tracking issue:** [#14381](https://github.com/Luminous-Dynamics/symthaea/issues/14381)  
**Implementation branch:** `feat/semi-aoscp-bench-v0.1`  
**Status:** bounded Bernoulli exact-reference subject; not a production SPC implementation.

## 1. Research thesis

In semiconductor manufacturing, an SPC chart does not observe every wafer uniformly. Physical inspection may become more frequent after prior alarms, model uncertainty, chamber events or process-risk indicators. Therefore, the observation policy helps determine the stream seen by the chart.

A control limit calibrated in observed-measurement count is not automatically calibrated in wafer, lot or operating-hour exposure. A process can have unchanged physical outcomes while a changed inspection policy alters false-alarm probability per production wafer and changes detection delay.

AOSPC makes both clocks explicit:

- **Physical exposure clock:** wafers, lots, process runs or operating hours.
- **Observation clock:** measurements actually selected, acquired, qualified and admitted to the chart.

Both must be reported. They are not interchangeable.

## 2. Literature motivation

Chen & Chen, *A Comprehensive Review of Statistical Process Control in Semiconductor Manufacturing: From Classical Control Charts to AI-Enhanced Fab Monitoring*, Applied System Innovation 2026, 9(11), 240, DOI 10.3390/asi9110240 (published 13 November 2026), identifies policy-generated selection bias in process means, variances, covariance structures and recalibrated control limits. It emphasizes that sampling probability may depend on process state, alarm history, model confidence and maintenance events. Its §7.4.2–7.6 and §11.6 call for statistically valid SPC under selective/state-dependent sampling and sampling-policy-aware control limits.

This is a complementary problem to active-metrology acquisition: even if the acquisition policy is good, the chart that consumes its observations may have incorrectly calibrated false alarms or run length if the observation mechanism is ignored.

## 3. Existing work reused — no duplication

AOSPC composes, but does not recreate:

- #13197 — observation-process-aware prediction, missingness and SPC baseline ladder.
- #13215 — predictive and classical SPC comparisons under chronological SECOM shift.
- #13298 — adaptive exploit + randomized audit, inclusion probabilities and population estimates.
- #13538 — decision-loss metrology policy tournament at equal physical-measurement budget.
- #14142 — shared physical selection, K1 qualification, delayed feedback tracking and independent population-audit trace.
- #14167/#14198 — delayed ACI and capacity-aware OCRC.
- #14169 — selected-sample conformal/FCR versus population coverage.
- #14361/#14363/#14366 — MEUB uncertainty provenance, covariance and evidence requalification.

**AOSPC owns only** the SPC monitoring-time semantics and the calibration/evaluation of false alarms and detection delay under adaptive observation.

It does not own measurement selection, propensity estimation, population estimation, calibration qualification, conformal risk control or generic anytime-risk allocation.

## 4. V0.1 exact subject

The first Rust reference is a Bernoulli attribute monitor:

- Each physical wafer has a latent binary outcome (Y_t) with in-control probability (p_0).
- Inspection indicator (S_t) is selected before the current outcome is revealed.
- Under the v0.1 predictable-policy contract, inspection probability (pi_t) depends only on the prior admitted monitoring state.
- When (S_t=0), the chart receives no observation; no negative label is invented.
- When (S_t=1), the result is assumed immediate and perfectly qualified for this first mathematical subject.
- An alarm occurs after a declared threshold of admitted positive observations.

For a fixed inspection probability (pi), the number of inspected positive wafers by physical horizon (T) is exactly Binomial((T,pi p_0)), so:

[
P(\text{alarm by }T)=P(\operatorname{Binomial}(T,\pi p_0)\ge r)
]

where (r) is the observed-positive alarm threshold.

For a predictable state-dependent policy (pi(k)), a finite-state dynamic program tracks the probability of each no-alarm state (k), the count of admitted positives, and computes exact alarm mass per physical wafer.

The output includes:
- in-control false-alarm probability by wafer horizon;
- in-control survival probability;
- expected inspections before alarm or horizon;
- expected physical wafers until alarm or horizon;
- pre-change false-alarm probability;
- post-change detection probability conditional on surviving the pre-change period;
- expected post-change wafer exposure and inspection workload, conditional on reaching the change point without an earlier alarm;
- explicit absence of conditional post-change metrics when survival to the change point is zero;
- states with zero inspection probability.

For an alarm threshold of two positive observations, an independent closed form is also used as an oracle. Let (a=\pi(0)), (b=\pi(1)), (p) be the in-control positive probability, (x=1-ap), (y=1-bp), and (T) the wafer horizon. The no-alarm state masses are:
- state zero: (x^T);
- state one, when (a\ne b): (\frac{a}{b-a}(x^T-y^T));
- state one, when (a=b): (Tapx^{T-1}).

Thus:
[
P(\text{alarm by }T)=1-x^T-m_1(T).
]
This closed form is independent of the production dynamic-programming transition and cross-checks the state-triggered policy fixtures.

This reference is an exact benchmark subject, not a generalized chart or a universal theorem.

## 5. Selection classes and claim boundaries

Every episode declares one selection class:

1. **Predictable past-only:** policy depends only on the prior monitoring filtration. V0.1 exact DP is applicable under the Bernoulli process assumptions.
2. **Current-proxy selected:** selection uses a current-wafer sensor/proxy. A qualified conditional outcome model (P(Y_t mid X_t, context)) or a justified propensity model is needed. Otherwise return UNIDENTIFIABLE.
3. **Outcome-dependent/MNAR:** selection depends on an unobserved current outcome or an unmodeled proxy. A selected-only chart cannot claim population alarm validity without additional assumptions or independent audit support.
4. **Unknown/incomplete:** missing policy history, clock semantics or selection receipts produce UNKNOWN/UNIDENTIFIABLE.

No generic inverse-propensity multiplier is allowed to collapse these distinct estimands.

## 6. Frozen analytic known answers

Machine-readable fixture: [SEMI_AOSPC_KNOWN_ANSWERS_V0_1.json](SEMI_AOSPC_KNOWN_ANSWERS_V0_1.json).

### 6.1 Fixed-rate benchmark

- Physical horizon: 100 wafers.
- In-control positive probability: 0.01.
- Inspection probability: 0.5 per wafer.
- Alarm threshold: 3 admitted positives.
- Effective per-wafer inspected-positive probability: 0.005.

Exact result:

[
P(\operatorname{Binomial}(100,0.005)\ge3)=0.014102916535847387
]

### 6.2 Same process, different adaptive policy

- Same horizon: 100 wafers.
- Same in-control probability: 0.01.
- Alarm after 2 admitted positives.
- Fixed comparator: (pi(0)=pi(1)=0.1).
- Adaptive comparator: (pi(0)=0.1,;pi(1)=0.8).

The exact state-dependent DP results are:

| Quantity | Fixed 10% | Adaptive 10%→80% |
|---|---:|---:|
| False alarm by wafer 100 | 0.4638068% | 2.9935506% |
| Expected inspections before alarm/horizon | 9.9845921 | 12.5143359 |
| Expected wafers before alarm/horizon | 99.8459213 | 98.9497911 |

The physical process distribution is unchanged. The sampling policy alone changes exposure-time false-alarm probability by more than sixfold. This is a synthetic exact subject, not fab data.

### 6.3 Change-point detection and censored exposure

A second closed-form subject tests detection after a process shift at wafer 51:

- physical horizon: 100 wafers;
- (p_0=0.01) before the change and (p_1=0.20) from wafer 51 onward;
- inspection policy (pi(0)=0.1,;pi(1)=0.8);
- alarm after two admitted positive measurements.

The closed-form state-mass oracle (separate from the production DP transition) gives:

| Quantity | Exact result |
|---|---:|
| False alarm before change | 0.8513946% |
| Survival to change point | 99.1486054% |
| Detection by wafer 100, conditional on surviving to change | 60.0730288% |
| Expected post-change wafer exposure until alarm or horizon, conditional on surviving to change | 34.2545081 wafers |
| Expected post-change inspections until alarm or horizon, conditional on surviving to change | 6.0536458 |

The two expected post-change quantities include right-censored paths that have not alarmed by the end of the 100-wafer horizon. They are not the mean delay conditional only on successful detection. The distinction is retained in the receipt schema.

## 7. Next benchmark tournament

V0.1 begins with the exact Bernoulli subject. Subsequent chart families should include:

- Shewhart/I-MR;
- Bernoulli p/np and c/u attribute charts;
- CUSUM;
- EWMA;
- ARIMA/state-space residual monitoring;
- PCA T²/Q with properly qualified covariance;
- online-GP dynamic sampling plus sampling-aware evaluation;
- sequential e-process/confidence-sequence monitors only under their exact filtration and conditional-model assumptions.

Adversarial episodes:
- fixed random inspection;
- state-triggered inspection after prior warnings;
- abrupt shift during reduced inspection;
- gradual drift and changed sample frequency;
- current-proxy selection;
- MNAR and zero-propensity strata;
- alarm-triggered feedback loops;
- measurement delay and out-of-order arrival;
- calibration revocation after a chart input;
- shared reference/common-cause errors;
- process mix changes and chamber/recipe imbalance;
- instrument downtime and queue saturation;
- policy revision mid-stream;
- incomplete event inventory or clock mapping.

## 8. Required metrics

Always report both clocks:

- false-alarm probability by fixed wafer/lot/hour horizon;
- ARL0 in inspected samples and physical exposure;
- ARL1 and detection delay in both clocks;
- detection probability within a declared physical-exposure horizon;
- false alarms per 1,000 wafers and per 1,000 qualified measurements;
- expected inspection burden and zero-propensity states;
- time/wafers without qualified observation;
- worst-stratum coverage by tool/chamber/recipe/product;
- random-audit population state and uncertainty;
- false investigation burden, false hold and operational delay;
- runtime, memory and chart update cost.

Do not compare raw ARL across different inspection policies without matched physical exposure and an explicit observation model.

## 9. Preregistered acceptance targets

Targets, not achievements:

- 100% exact known-answer parity for fixed-rate and v0.1 predictable state-dependent DP fixtures.
- 0 population-validity claims for MNAR, current-proxy-unmodeled, zero-support or incomplete-policy episodes.
- 0 event-time/arrival-time substitutions.
- 100% deterministic replay of the selection-policy input and alarm report.
- Empirical Monte Carlo false-alarm confidence intervals should contain the exact DP result at preregistered simulation precision; multiplicity and Monte Carlo error must be reported.
- Improve detection delay at a fixed **exposure-time** false-alarm budget, not by comparing unequal observation counts.
- False alarms, false holds, monitoring gaps and UNKNOWN outputs reported separately; blanket alarm suppression or blanket abstention is not a pass.

## 10. Implementation sequence

1. Freeze exposure-clock, observation-clock, filtration and selection-class semantics.
2. Implement fixed-rate exact known answer and independent oracle.
3. Implement predictable state-dependent dynamic-programming oracle and metamorphic controls.
4. Add delayed-label and K1-qualified admission from existing SEMI evidence owners.
5. Compare Shewhart/CUSUM/EWMA under matched physical-exposure false-alarm budgets.
6. Compose selection propensities and randomized audits separately for population inference.
7. Add autocorrelated and multivariate process models using MEUB covariance dependencies.
8. Compare in read-only fab shadow mode against incumbent SPC before any operational claim.

## 11. Nonclaims

V0.1 is a benchmark subject, not a certified SPC product, production monitoring service, control plan, equipment command path or proof that an unmeasured wafer is safe. Exact validity under the declared synthetic filtration does not prove that a real fab's selection mechanism, physical measurement process, null model or event inventory is correct.

## References

- Chen & Chen (2026), DOI 10.3390/asi9110240.
- Han et al. (2025), DOI 10.1109/TSM.2025.3531920.
- NIST SI for Manufacturing / TIDAL: https://www.nist.gov/programs-projects/super-intelligence-si-manufacturing.
- JCGM/BIPM Guides: https://www.bipm.org/en/web/guest/publications/guides.
