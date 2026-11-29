# MEUB Joint Moment-Region Robust Risk Bounds v0.1

**Identifier:** MEUB-MOMENT-REGION-001  
**Issue:** [#14424](https://github.com/Luminous-Dynamics/symthaea/issues/14424)  
**Parent:** [#14413 — finite-support exact-moment ambiguity](https://github.com/Luminous-Dynamics/symthaea/issues/14413)  
**Protocol status:** preregistered research draft; no finite-sample coverage, physical support qualification, fab risk or Rust test pass is claimed.

## 1. Purpose

The exact-moment v0.1 solver in #14413 receives an exact mean and raw second moment. This is useful for a known-answer mathematics kernel, but a real production process rarely supplies population moments as exact constants. A fab obtains finite, temporally structured measurements through operational selection, K1 qualification, independent audits, delayed labels and nonresponse.

This extension accepts a **jointly qualified rectangular confidence region** for mean and raw second moment, and bounds decision risk over every finite-support distribution whose moments lie inside that region.

It does not construct the confidence region or assert its coverage. It consumes a region certificate from the sampling/estimation/qualification owners.

## 2. Paradigm shift

Avoid the unsupported chain:

sample mean/variance → pretend exact population moments → one risk number.

Use:

frozen population and sampling design
→ K1-qualified physical outcomes
→ externally constructed *simultaneous* moment region
→ finite-support robust optimization
→ exact risk interval + primal witness + dual proof.

The solver makes remaining moment uncertainty visible rather than hiding it behind a parametric point fit. It remains finite-support and exact-arithmetic; it does not imply a continuous-support theorem.

## 3. Composition boundary

This is only a moment-region propagation kernel. It composes with, but does not duplicate:

- #13913: population-round observation-process trace across physical acquisition, K1 qualification, feedback retention and independent audit.
- #13988: fixed-budget randomized audit with exact first- and second-order inclusion probabilities.
- #13514: continuous VM target-error estimation under the existing stratified SRSWOR design.
- #13980 / #13646: qualification missingness and population-coverage identification.
- #14381 / #14382: adaptive-observation SPC with production-exposure clock.
- #14413 / #14418: exact-moment finite-support ambiguity and proof-carrying sharp bounds.

No second sampler, propensity model, audit estimator, delayed-feedback controller or SPC alarm controller is introduced here. An upstream owner must produce the region and establish its scope/coverage assumptions.

## 4. Mathematical contract

Let the finite support be sorted, distinct rational values:

\[
x_1 < \dots < x_m,\qquad 3\le m\le 8.
\]

For a probability vector \(p\):

\[
p_j\ge0,\qquad \sum_jp_j=1,
\]

\[
\mu_L\le\sum_jp_jx_j\le\mu_U,
\]

\[
m_{2,L}\le\sum_jp_jx_j^2\le m_{2,U}.
\]

The admissible set is the intersection of the probability simplex and the supplied rectangle in the first/raw-second-moment plane. The rectangle must be a **simultaneous joint region**, not two unadjusted marginal intervals.

For a frozen per-support loss/event vector \(g_j\in[0,1]\), compute:

\[
L=\min_p\sum_jp_jg_j,\qquad U=\max_p\sum_jp_jg_j
\]

subject to the support and moment-region constraints.

### 4.1 Why finite vertex enumeration is complete

There is one normalization equality and at most two independent active moment inequalities at an extreme point. The active equality matrix therefore has rank at most three, so an extreme distribution has at most three positive masses.

Enumerate:
- one positive support point, with no moment boundary required;
- two positive support points, with one active boundary selected from mean lower/upper or raw-second-moment lower/upper;
- three positive support points, with one active mean boundary and one active raw-second-moment boundary.

For every candidate, solve its square rational system exactly, reject singular systems and negative masses, then check the complete moment rectangle. Deduplicate by canonical mass vector. At most \(\binom{8}{1}+4\binom{8}{2}+4\binom{8}{3}=8+112+224=344\) raw support/active-boundary combinations are considered before singularity and feasibility filtering.

The minimum and maximum of a linear objective over this compact polytope occur at vertices. The above enumeration is therefore complete for this v0.1 rectangular finite LP.

### 4.2 Proof-carrying dual bounds

For coefficients \(a,b,c\), let \(q(x)=a+bx+cx^2\).

A lower certificate proves:

\[
q(x_j)\le g_j\quad\forall j
\]

and emits:

\[
L_{\mathrm{dual}}=a+\min_{\mu\in[\mu_L,\mu_U],\ m_2\in[m_{2,L},m_{2,U}]}
(b\mu+cm_2).
\]

An upper certificate proves:

\[
q(x_j)\ge g_j\quad\forall j
\]

and emits:

\[
U_{\mathrm{dual}}=a+\max_{\mu\in[\mu_L,\mu_U],\ m_2\in[m_{2,L},m_{2,U}]}
(b\mu+cm_2).
\]

The rectangle support function is evaluated exactly, selecting the endpoint independently by the sign of each coefficient. The report must include:
- lower and upper primal witness mass vectors;
- their actual first and raw second moments;
- dual polynomial coefficients;
- per-support exact slacks;
- the moment-region corner used by the dual support function;
- exact dual objective.

The verifier checks primal feasibility, objective attainment, pointwise dual inequalities, and equality between primal and dual objectives. A result without matching primal and dual endpoints is not a sharp certificate and must not return numeric guarantees.

## 5. Joint moment-region evidence

A region admission receipt must bind:
- the measurand, physical and squared units, specification/objective revision;
- the physical support envelope and its applicability evidence;
- the simultaneous joint mean/raw-second-moment region;
- coverage level and method/procedure revision;
- population frame identity and digest;
- chronological/event-time window and availability cutoff;
- operational selection/audit design digest and inclusion-probability evidence where applicable;
- K1-qualified outcome evidence and explicit missing/nonresponse disposition;
- estimator and finite-population correction/covariance treatment;
- common-cause/source lineage;
- issuer/authority, validity interval, source reference and digest.

A declared “95%” without the actual simultaneous construction is not a coverage argument. Bonferroni, max-statistic, joint covariance, design-based or another method can be used upstream, but it must be explicit and correctly scoped.

If only marginal intervals are supplied without a simultaneous region guarantee, or if selection positivity, nonresponse or K1 qualification is unresolved, return INDETERMINATE. This solver verifies the shape and receipt integrity; it does not authenticate the issuer or prove the upstream coverage theorem.

## 6. Frozen known-answer fixture

The machine-readable fixture is [SEMI_MEUB_MOMENT_REGION_KNOWN_ANSWERS_V0_1.json](./SEMI_MEUB_MOMENT_REGION_KNOWN_ANSWERS_V0_1.json).

Support:

\[
x=[-2,-1,0,1,2]\ \mathrm{nm}
\]

Specification event: \(|X|\ge2\,\mathrm{nm}\), with \(g=[1,0,0,0,1]\).

Joint moment region:

\[
\mu\in[-1/10,1/10]\ \mathrm{nm},
\qquad
m_2\in[9/10,11/10]\ \mathrm{nm}^2.
\]

Expected sharp risk interval:

\[
P(|X|\ge2\ \mathrm{nm})\in[0,11/40]=[0,0.275].
\]

Lower primal witness:

\[
p_L=[0,11/20,0,9/20,0],\quad
\mu_L^{(w)}=-1/10,\quad m_{2,L}^{(w)}=1,\quad g^Tp_L=0.
\]

Upper primal witness:

\[
p_U=[13/80,0,29/40,0,9/80],\quad
\mu_U^{(w)}=-1/10,\quad m_{2,U}^{(w)}=11/10,\quad g^Tp_U=11/40.
\]

Lower dual certificate is \(q_L(x)=0\); all slacks equal \(g_j\), and its dual objective is 0.

Upper dual certificate is \(q_U(x)=x^2/4\); its support slacks in support order are \([0,1/4,0,1/4,0]\), and its dual objective is \(m_{2,U}/4=11/40\).

An independent rational vertex enumeration finds 20 unique feasible vertices for this fixture; the objective values attained by those vertices are:

\[
\{0,1/30,2/15,1/6,1/5,9/40,11/40\}.
\]

The lower and upper witnesses above are valid feasible distributions; they need not themselves be extreme points when multiple optimal distributions exist.

The original exact-moment fixture in #14413 is recovered when the rectangle degenerates to \(\mu_L=\mu_U=0\) and \(m_{2,L}=m_{2,U}=1\), producing \([0,1/4]\).

This is a mathematical fixture, not physical evidence. With missing evidence fields, production admission must return INDETERMINATE.

## 7. Adversarial and metamorphic suite

1. Frozen region yields exact [0, 11/40], both primal witnesses and both dual certificates.
2. Degenerate exact-moment region reproduces #14413 [0, 1/4].
3. Widening either moment interval cannot narrow the risk interval, provided the resulting region remains feasible.
4. Narrowing a region cannot widen the risk interval, provided the narrowed region remains feasible.
5. Correlated upstream regions conservatively enclosed by a rectangle may widen results but may not omit any point from the admitted joint set.
6. Marginal intervals without joint coverage receipt -> INDETERMINATE.
7. Missing/revoked/out-of-scope support or moment-region evidence -> INDETERMINATE.
8. Infeasible support/region constraints -> INFEASIBLE_INPUT, never repaired.
9. Support permutation and rational normalization preserve canonical results.
10. One-, two- and three-point vertices; symmetric support; redundant active boundaries; exact degenerate regions.
11. Exact primal witness feasibility and objective replay.
12. Exact dual polynomial inequalities, slacks and rectangle support-function objective.
13. Overflow, malformed rationals, duplicate support and missing support are explicit non-results.
14. Observed value outside support -> OUT_OF_ENVELOPE.
15. Tampered region, method, population or authority digest invalidates replay.

## 8. Industry comparisons and metrics

Compare against:
- exact-moment MEUB ambiguity (#14413/#14418);
- interval-moment robust MEUB (this work);
- quadratic-Gaussian MEUB (#14393);
- first-order GUM/delta method;
- Monte Carlo under a selected parametric distribution;
- finite scenario robust baselines;
- public CMP dynamic-sampling/online-GP work where the target and sampling protocol permit a matched comparison;
- industrial dynamic VM baselines only with matched population, target, unit and evidence budget.

Do not compare only MAE or prediction latency. Report:
- interval width and coverage of held-out/simulator truth;
- false-safe decision frequency and worst-case decision regret;
- abstention/INDETERMINATE frequency;
- selection-policy and qualification-missingness sensitivity;
- physical measurements, qualified-label yield, reference-method cost and turnaround;
- support violations and K0-to-K1 requalification effects;
- solver runtime and support size.

The primary objective is **minimum worst-case decision loss per unit of qualified physical-metrology cost**, subject to independently verified support, population, region coverage, and wafer-exposure risk constraints.

## 9. Preregistered targets

- 100% exact parity with an independent rational vertex oracle.
- 100% primal witness and dual certificate verification.
- 0 numeric risk claims from unqualified moment-region inputs.
- 0 false narrowing when moment-region uncertainty widens.
- 0 silent repair of infeasible/out-of-envelope cases.
- 100% deterministic replay and digest parity.
- Runtime and number of candidates reported for support 3–8; no silent approximation beyond limits.

Prospective research hypothesis: narrower *valid* risk intervals and lower worst-case regret than a Gaussian point-risk baseline on preregistered non-Gaussian small-sample challenges, without under-covering any admitted joint region. This is not an achieved performance claim.

## 10. Nonclaims

No new sampling/selection policy, audit estimator, missingness correction, conformal theorem or SPC controller. No continuous-support distribution-free theorem, no automatic joint coverage from marginal intervals, no calibrated real-fab defect probability, no production-savings claim, and no wafer/recipe control authority.
