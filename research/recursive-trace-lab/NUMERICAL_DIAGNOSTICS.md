# Numerical diagnostics for finite-state trace and handoff solves

**Status: reference-solver diagnostics added 2026-12-17; compiler validation pending.**

## 1. Problem

The first-return and first-hit equations require solves of the form

\[
AX=B,\qquad A=I-Q.
\]

When a reachable hidden block is close to non-transient, A can be ill
conditioned. A small absolute residual alone is not meaningful across
different scales, and a minimum elimination pivot is not a condition number.
A backward-stable solve can still have large forward error when the problem
itself is ill conditioned.

## 2. Diagnostics now returned

The Rust reference uses partial-pivoted dense Gaussian elimination and
reports:

1. **Maximum absolute residual**
   \[
   r_{\max}=\max_{i,j}|(AX-B)_{ij}|.
   \]
2. **Maximum componentwise normalized backward error**
   \[
   \eta_c=\max_{i,j}
   \frac{|(AX-B)_{ij}|}
   {\sum_k |A_{ik}||X_{kj}|+|B_{ij}|}.
   \]
   A zero denominator with zero residual contributes zero; a zero denominator
   with nonzero residual is non-finite and rejected.
3. **Minimum absolute elimination pivot**, explicitly diagnostic only and
   not an estimate of cond(A).

Both trace and first-hit diagnostics expose the absolute residual and
componentwise backward error. Solver errors include both values.

The current reference implementation retains an absolute residual rejection
threshold of 1e-8 and rejects non-finite normalized backward error. The
normalized metric is currently surfaced for analysis; it has not yet been
calibrated as a universal acceptance threshold across matrix sizes and
conditioning regimes.

## 3. What backward error guarantees

If eta_c is small, the computed solution exactly solves a nearby componentwise
perturbed linear system, under the standard interpretation of the componentwise
backward-error measure. It does **not** imply that X is close to the exact
solution without a condition estimate. In particular:

- A nearly recurrent hidden class can make (I-Q)^(-1) large.
- Small residual and small backward error can coexist with substantial forward
  error when cond(I-Q) is large.
- Pivot size alone cannot replace a matrix condition estimator.
- The current thresholding is a conservative engineering guard, not a
  posterior error certificate.

## 4. Required next numerical work

1. Add a 1-norm or infinity-norm reciprocal condition estimate (e.g. a
   Hager-Higham estimator using the existing factorization) and verify it
   against exact small matrices.
2. Add iterative refinement and report both backward error before and after.
3. Differential-test partial pivoting against a mature dense linear algebra
   backend on well-conditioned and near-transient matrices.
4. For small rational fixtures, compare against exact Fraction solutions.
5. Add interval or verified error bounds before claiming trusted forward
   probabilities close to recurrent boundaries.
6. Keep dense Gaussian elimination as a correctness reference; add a sparse
   solver only after measuring density, fill-in, and break-even sizes.

## 5. Benchmarks

Create matrix families with controlled spectral gap / return probability:
- one hidden state with self-loop 1-delta over logarithmic delta values;
- long transient chains;
- nearly decomposable SCCs;
- branching hidden graphs with rare exits;
- multi-target first-hit systems;
- random sparse and dense transient kernels.

Report absolute residual, componentwise backward error, reciprocal condition
estimate, forward error against exact or high-precision references, and runtime.
Partition results into well-conditioned, borderline, and ill-conditioned
regimes. Do not aggregate these into one mean.

Suggested screening targets:
- componentwise backward error <= 1e-12 for well-conditioned small/medium
  reference cases;
- forward error and probability mass-balance within declared tolerances when
  the estimated condition number makes double precision adequate;
- explicit uncertain/reject status when a validated error bound cannot
  establish probability accuracy;
- no row renormalization to hide residual or probability mass loss.
