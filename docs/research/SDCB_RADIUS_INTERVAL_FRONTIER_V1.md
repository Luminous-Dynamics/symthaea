# SDCB interval-valued robustness-radius frontier v1

**Status:** specification and machine-readable known-answer extension authored on the #14310 branch. The seven frontier points were checked with exact rational arithmetic in the authoring runtime. The new cases are not yet integrated into the Rust harness; Rust compilation, hosted CI, and independent repository-side replay remain pending.

## Why this matters

Robust sample complexity is not a smooth tuning curve in the uncertainty radius. The 2026 analysis by Vallinayagam, Pensia and Jog shows that robust binary-testing sample complexity can change by polynomial factors under small changes in the contamination radius, and can differ by polynomial factors when the radius is known exactly versus only approximately. SDCB must therefore qualify the radius itself rather than treating an estimated value as ground truth.

## Exact reduction for this fixture

This file extends only the symmetric Bernoulli family

\[
p_0=\tfrac14,\qquad p_1=\tfrac34,
\]

with a common total-variation radius \(\epsilon\). When the radius is known only to satisfy

\[
\epsilon\in[\epsilon_{lo},\epsilon_{hi}],
\]

the robust family is the union over that interval. For this one-parameter monotone fixture, the least-favourable endpoints are

\[
q=\tfrac14+\epsilon_{hi},\qquad
p=\tfrac34-\epsilon_{hi}.
\]

This is an exact upper-envelope reduction for this specific symmetric Bernoulli case. It is not a generic claim about unequal radii, Huber contamination, dependence, or continuous distributions.

The two probability families touch at

\[
\epsilon_{hi}=\tfrac14.
\]

At or above that boundary, a common-law witness exists. No sample count from the unchanged binary channel can guarantee worst-case power greater than the test size. The correct disposition is **OVERLAP**, not a larger sample-size recommendation.

## Frozen frontier

All rows use \(\alpha=0.05\) and target worst-case power \(0.80\). The displayed powers are decimals for readability; the pass/fail comparisons and predecessor failures were evaluated using exact rational arithmetic.

| Radius interval | Upper radius | Minimum n | Power at n | Power at n-1 |
|---|---:|---:|---:|---:|
| [0, 0] | 0 | 6 | 0.8429687500000000 | 0.7359375000000000 |
| [1/100, 1/20] | 0.05 | 10 | 0.8523826800000000 | 0.7873044666666667 |
| [1/20, 1/12] | 0.083333… | 14 | 0.8200725950764052 | 0.7893822644470416 |
| [1/10, 3/20] | 0.15 | 39 | 0.8088280960228843 | 0.7985703935225609 |
| [3/20, 1/5] | 0.20 | 154 | 0.8013338295815908 | 0.7970027755754202 |
| [1/5, 9/40] | 0.225 | 619 | 0.8010582244185673 | 0.7999950358332775 |
| [9/40, 6/25] | 0.24 | 3864 | 0.8000952630586549 | 0.7999232927585548 |

The near-boundary growth is the key signal: a small radius increment from 0.225 to 0.24 increases the required sample count from 619 to 3864. The next test must densely resolve the frontier and explicitly include touching and overlapping intervals; interpolation of \(n^*(\epsilon)\) is not an acceptable guarantee.

## Radius uncertainty is a second sampling problem

There are three distinct contracts:
1. **Known radius:** epsilon is a traceable fixed input.
2. **Deterministic interval:** a justified statement guarantees epsilon lies in a declared [lo, hi] interval. Use hi in this fixture.
3. **Confidence-bounded radius:** independent reference/calibration data produce an upper confidence bound with explicit coverage probability and dependence assumptions.

The third case has a joint error-budget obligation. If the radius bound covers the true radius with probability at least \(1-\delta\), and the downstream test is sized at \(\alpha_{test}\) only on the coverage event, then absent a stronger joint construction,

\[
\Pr(\text{false positive})\leq
\delta+(1-\delta)\alpha_{test}.
\]

Therefore require

\[
\delta+(1-\delta)\alpha_{test}\leq\alpha_{total}.
\]

For \(\delta<\alpha_{total}\), a conservative allocation is

\[
\alpha_{test}\leq
\frac{\alpha_{total}-\delta}{1-\delta}.
\]

Do not report \(\alpha_{test}\) as the unconditional Type-I guarantee. Reference observations need their own cost, provenance, instrument identity, calibration ancestry, and source-block/common-cause treatment.

## Next executable gates

- Integrate the interval input by calling the existing #14310 exact NP routine at epsilon_hi; do not implement a second optimizer.
- Add exact tests for interval nesting, upper-endpoint least favourability, monotonicity of worst-case power in epsilon_hi, predecessor-n minimality, and boundary overlap at 1/4.
- Add negative controls where epsilon_lo is small but epsilon_hi crosses 1/4; a midpoint plug-in must fail the test.
- Add reference-confidence fixtures with a declared delta and verify the unconditional alpha budget algebraically.
- Report the joint frontier over sensor observations, reference/calibration observations, compute, elapsed time, and terminal decision loss.
- Compose experiment choice with #13567 EVSI / exact decision regret; reference acquisition must be selected for decision value, not to maximize a generic estimate-precision score.
- Keep correlated reference ancestry and dependence with #13904/#14230 explicit.

## Claim boundary

This is a synthetic Bernoulli benchmark extension. It does not establish physical sensor performance, metrological traceability, a new sequential-testing theorem, or SOTA superiority. The published robust-testing result is the comparator and motivation; SDCB's contribution here is to operationalize uncertainty in the uncertainty-radius contract, expose the joint acquisition/error-budget problem, and make unresolved overlap explicit.
