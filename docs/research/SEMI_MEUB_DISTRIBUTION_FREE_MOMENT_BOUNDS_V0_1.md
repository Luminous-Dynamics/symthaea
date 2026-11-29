# MEUB Distribution-Ambiguity Benchmark v0.1

**Identifier:** MEUB-DIST-AMBIGUITY-001  
**Issue:** [#14413](https://github.com/Luminous-Dynamics/symthaea/issues/14413)  
**Parent:** [#14361 — Manufacturing Evidence Uncertainty Budget](https://github.com/Luminous-Dynamics/symthaea/issues/14361)  
**Protocol status:** research draft; no physical support envelope, production risk, or Rust qualification is claimed.

## 1. Purpose

MEUB currently has a covariance-aware linear propagation path, a joint multi-output covariance path, and an exact quadratic-Gaussian path. The last is exact only conditional on a declared multivariate Gaussian source model. That condition matters: a mean and covariance do not identify tail probabilities, and a Gaussian assumption must not silently become a metrology fact.

This benchmark adds a sharply bounded alternative:

> When a finite support envelope and a finite set of moments are qualified, compute the minimum and maximum decision risk over **all probability distributions on that support that satisfy those moments**.

The output is an interval plus constructive extremal probability distributions. The benchmark does not select one arbitrary distribution, turn the interval midpoint into a confidence score, or claim anything about outcomes outside the supported envelope.

## 2. Paradigm shift

Point-distribution propagation asks: “What risk follows if this selected distribution is correct?”

Moment-ambiguity propagation asks: “What is the smallest and largest risk compatible with the physical support and the moment evidence we can actually defend?”

The latter makes distributional ignorance visible. It is useful when a Gaussian/parametric fit is not established, when only first and second moments are trusted, or when the decision is dominated by specification tails.

This is not a new uncertainty ledger. It is a MEUB propagation mode that consumes the same source identity, covariance/dependence, authority, time, unit, calibration and K0/K1 lineage.

## 3. V0.1 mathematical problem

Let the declared scalar support be the sorted set of distinct rational points:

\[
x_1 < x_2 < \cdots < x_m, \qquad 3 \le m \le 8.
\]

Let \(p_j\) be unknown probability masses. Given a qualified mean \(\mu\) and raw second moment \(m_2\), the admissible set is:

\[
\mathcal P = \left\{p \in \mathbb Q^m :
p_j\ge 0,\;
\sum_j p_j=1,\;
\sum_j p_j x_j=\mu,\;
\sum_j p_j x_j^2=m_2
\right\}.
\]

The constraint matrix has three rows and full row rank because the support contains at least three distinct points. Variance is converted to the raw second moment only through:

\[
m_2 = \sigma^2 + \mu^2.
\]

For a predeclared per-support loss/event vector \(g\), compute both exact extrema:

\[
L = \min_{p\in\mathcal P} p^T g, \qquad
U = \max_{p\in\mathcal P} p^T g.
\]

The objective vector is part of the frozen request and has one value per support point. V0.1's primary objective is a binary specification-event indicator, but the mathematical kernel accepts a bounded rational per-support loss vector in [0,1]. Do not allow an evaluator to add an objective after seeing the hidden outcome.

### Why three-point basis enumeration is complete

A linear objective over a non-empty bounded polytope attains an optimum at a basic feasible solution. Here the equality matrix has rank three, so every basic feasible solution has at most three non-zero masses. Enumerating every three-column non-singular basis, solving its three equality constraints exactly, retaining non-negative solutions, and checking exact moment closure therefore finds every candidate vertex needed for both extrema. Degenerate vertices with fewer than three positive masses are represented by one or more extended non-singular bases with zero mass in the added columns.

This is an exact finite LP oracle for the declared constraints. It is not an approximation to a continuous-support moment problem.

### Proof-carrying optimality

Each extremal result also carries a dual quadratic-polynomial certificate:

\[
q(x)=a+bx+cx^2.
\]

For the lower bound, the certificate proves \(q_L(x_j)\le g_j\) for every support point. For the upper bound, it proves \(q_U(x_j)\ge g_j\). The dual objective is:

\[
a+b\mu+cm_2.
\]

The verifier checks every pointwise inequality and slack exactly, verifies the dual objective equals the reported bound, and independently checks that the primal witness masses are non-negative, sum to one, reproduce both moments, and attain that same bound. This gives a compact primal/dual proof of sharpness rather than asking a consumer to trust the basis-enumeration implementation. The evidence-gated report digest covers both witnesses and both certificates.

## 4. Exact arithmetic and deterministic rules

- All support values, moment values, objective values and masses are exact reduced rationals.
- JSON encodes rational values as `"numerator/denominator"` strings; denominator is positive and non-zero.
- Arithmetic uses checked integer operations and GCD reduction. Overflow returns `ARITHMETIC_OVERFLOW`; it must never saturate, wrap, round or fall back to floating point.
- Support points are sorted and unique before solving. Duplicate points are invalid input, not extra probability bins.
- Enumerate all index triples in lexicographic order. Skip singular bases. Validate every candidate mass exactly.
- Verify `sum(p)=1`, `sum(p*x)=mu`, `sum(p*x*x)=m2` exactly before evaluating the objective.
- Select the lexicographically first witness when multiple witnesses attain the same extremum. Preserve all ties only in an optional diagnostic mode.
- A complete feasible input with no feasible basic solution is `INFEASIBLE_INPUT`. A missing or unqualified support/moment source is `INDETERMINATE`. These are different states.
- Never regularize an infeasible moment set, clip negative mass, widen the support, or inject a normal distribution.

## 5. Evidence and qualification boundary

A support list is not itself evidence that the process outcome is bounded by those values. A physically meaningful support envelope requires an authorized method/applicability record, bounded operating envelope, population and time scope, source identity, digest, and competent qualification.

Each support point is bound to:
- measurand, subject/population, unit and specification revision;
- physical/process applicability envelope and its evidence reference;
- source method/instrument/reference/calibration identity;
- validity interval and event/availability clocks;
- common-cause/dependence lineage where shared sources are involved.

Each moment is bound to:
- the same measurand, population, unit and time scope;
- the exact source evidence and estimator/uncertainty method;
- effective sample count and selection/acquisition mechanism;
- calibration/K1 qualification and revision;
- source digest and the MEUB source-contribution lineage.

A missing selection history, unknown dependence, unsupported scope, incomplete calibration history or stale source does not become a known moment. Use `INDETERMINATE`.

An observed outcome outside the declared support returns `OUT_OF_ENVELOPE`. It is preserved as an adversarial contradiction of the envelope and triggers a new K1 assessment. It is not clipped to the nearest support point.

K0 remains the immutable as-issued result. A calibration, reference, population, support-envelope or moment correction produces a new K1 assessment with explicit impact closure; it does not rewrite the original report.

## 6. Frozen known-answer fixture

The machine-readable fixture is [SEMI_MEUB_DISTRIBUTION_FREE_MOMENT_BOUNDS_V0_1.json](./SEMI_MEUB_DISTRIBUTION_FREE_MOMENT_BOUNDS_V0_1.json).

Declared mathematical support:

\[
x = [-2,-1,0,1,2]\;\text{nm},\quad
\mu=0\;\text{nm},\quad
\sigma^2=1\;\text{nm}^2,\quad
m_2=1\;\text{nm}^2.
\]

Specification event: \(|X|\ge 2\;\text{nm}\), with objective vector \([1,0,0,0,1]\).

The exact risk interval is:

\[
P(|X|\ge 2\;\text{nm}) \in [0,1/4].
\]

Lower witness, in support order \([-2,-1,0,1,2]\):

\[
p^{\mathrm{lo}}=[0,1/2,0,1/2,0].
\]

Upper witness:

\[
p^{\mathrm{hi}}=[1/8,0,3/4,0,1/8].
\]

Both witnesses sum to one, have mean zero and variance one, and use only declared support points. The first assigns zero mass to the failure event; the second assigns one quarter. Thus the same support, mean and variance do not determine the tail probability.

The exact lower dual polynomial is \(q_L(x)=-1/3+x^2/3\), with pointwise slacks \([0,0,1/3,0,0]\) in support order. The exact upper dual polynomial is \(q_U(x)=x^2/4\), with pointwise slacks \([0,1/4,0,1/4,0]\). Their moment expectations are exactly 0 and 1/4, respectively, matching the primal witnesses. Together these establish the sharp interval with exact primal/dual certificates.

**Important:** this is a mathematical oracle fixture. It does not contain physical support or metrology evidence. A production admission attempt using this fixture without separately qualified physical sources must return `INDETERMINATE`; only the isolated solver test bypasses evidence admission.

## 7. Adversarial and metamorphic cases

| ID | Mutation / condition | Required disposition |
|---|---|---|
| M01 | Frozen five-point known answer | Exact [0, 1/4] and both witnesses |
| M02 | Same moments, two distinct feasible witness distributions | Preserve risk ambiguity |
| M03 | Complete but inconsistent support/moments | `INFEASIBLE_INPUT` |
| M04 | Missing, revoked or out-of-scope support evidence | `INDETERMINATE` / new K1 impact |
| M05 | Strict versus inclusive threshold | Follow frozen objective comparator exactly |
| M06 | Support input permutation | Identical bounds; canonical witness after sort |
| M07 | Unit rescaling | Probabilities invariant; moments scale dimensionally |
| M08 | Objective-vector permutation | Only corresponding objective output changes |
| M09 | Duplicate support, malformed rational, zero denominator | Reject input |
| M10 | Observed outcome outside support | `OUT_OF_ENVELOPE`; preserve contradiction |
| M11 | Restrict support to a subset, still feasible | Admissible distribution set cannot grow; interval cannot widen |
| M12 | Widen support while retaining old points | Admissible set cannot shrink; interval cannot falsely narrow |
| M13 | Relax moment equalities to larger admissible intervals (future version) | Interval cannot falsely narrow |
| M14 | Integer arithmetic overflow | Explicit `ARITHMETIC_OVERFLOW` |
| M15 | Incomplete selection/population lineage for moments | `INDETERMINATE` |

## 8. Comparators and industry positioning

Keep the claims separate:

1. **Linear MEUB:** exact covariance propagation for the declared linear map and qualified covariance.
2. **Quadratic-Gaussian MEUB:** exact first two output moments conditional on the declared multivariate Gaussian source model and quadratic response.
3. **First-order GUM/delta method:** useful local approximation, not a tail-risk certificate.
4. **Monte Carlo:** empirical calculation under a selected distribution; compare convergence and cost, but do not call it a guarantee over the entire moment ambiguity set.
5. **Finite scenario robust EVSI:** worst-case over a supplied finite set of models, not all finite-support distributions satisfying moment equations.
6. **Finite-support moment ambiguity:** exact sharp bounds over the declared finite support and moment equalities.

Relevant industrial context:
- Han et al.'s NIST-hosted work evaluates online Gaussian-process virtual metrology with uncertainty-aware dynamic sampling on public CMP data. It is a strong adaptive-sampling comparator; this benchmark does not compete on its predictive MAE claim.
- Bertelson et al. (2026) report an integrated linear-Gaussian dynamic VM, metrology-selection and model-adaptation framework using 114,774 wafers from a 300 mm plasma-etch fab. This is a serious industrial reference point. MEUB distribution ambiguity is complementary: test the validity of risk claims when distributional shape is not sufficiently qualified.

A fair comparison must match the exact target, chronological split, physical support evidence, population, moment sources, qualified metrology budget, turn-around and decision loss. Report predictive accuracy, tail-risk interval width, false-safe decisions, abstention, and computation separately.

## 9. Benchmark metrics and targets

Preregister these targets before confirmatory runs:

- 100% exact known-answer lower/upper bound parity against an independent rational basis enumerator.
- 100% exact primal witness feasibility and objective replay.
- 100% exact dual polynomial inequality, slack-vector and strong-duality verification.
- Zero unsupported numeric risk claims when support or moment qualification is missing.
- Zero silent repairs for infeasible constraints, arithmetic overflow or out-of-envelope observations.
- 100% deterministic replay and input/report digest parity.
- Measure interval width, decision reversals, worst-case regret, abstention rate and support size.
- Report runtime and number of basis triples; reject input above the declared support cap rather than silently approximate.

**Research hypothesis:** on a preregistered non-Gaussian challenge suite, moment-ambiguity policies will have lower worst-case decision regret and fewer false-safe promotions than a matched Gaussian point-model policy while remaining exact on all finite-support fixtures. This is untested.

## 10. Roadmap

1. Freeze protocol and JSON fixture.
2. Implement the exact scalar rational basis enumerator in Rust, support size 3–8.
3. Add an independently written exhaustive basis oracle, metamorphic/property tests, and tamper corpus.
4. Compose outputs with the existing MEUB K0/K1 and source-dependency receipts.
5. Add multiple decision objectives and multi-output vector support.
6. Extend to interval-valued moments and support uncertainty only with explicit monotonicity and feasibility semantics.
7. Explore semidefinite moment relaxations for continuous or higher-dimensional supports only as later work; report primal/dual bounds and relaxation gaps, never label a relaxation exact without a proof.
8. Run matched public-data comparisons where physical support and target semantics can be established, then prospective read-only fab shadow evaluation.

## 11. Nonclaims

No continuous-support distribution-free theorem; no universal tail guarantee; no real-fab defect probability calibration; no production savings; no fab safety certification; no wafer disposition, process-control or recipe-write authority. V0.1 is exact only for the finite support and exact moment constraints admitted by its input.
