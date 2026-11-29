# MEUB multi-output joint uncertainty propagation v0.1

**Tracking issue:** [#14384](https://github.com/Luminous-Dynamics/symthaea/issues/14384)  
**Parent protocol:** [#14361](https://github.com/Luminous-Dynamics/symthaea/issues/14361)  
**Scalar kernel:** [#14366](https://github.com/Luminous-Dynamics/symthaea/pull/14366)  
**Status:** bounded linear same-unit joint propagation; no standards-conformance or physical measurement claim.

## 1. Objective

The scalar MEUB evaluator computes a marginal variance for one output:

```text
Var(y) = a * Sigma_x * transpose(a)
```

Manufacturing decisions often use several quality measurands together. This increment computes their joint output covariance:

```text
Sigma_y = A * Sigma_x * transpose(A)
```

It retains the off-diagonal covariance terms that arise when outputs share reference standards, instruments, sensors, environmental factors or upstream process variables.

This follows the multiple-output uncertainty problem addressed by JCGM 102:2011. It is not a new experimental-design optimizer or an automated conformity authority.

## 2. Frozen known-answer subject

Machine-readable fixture: [SEMI_MEUB_MULTIOUTPUT_KNOWN_ANSWERS_V0_1.json](SEMI_MEUB_MULTIOUTPUT_KNOWN_ANSWERS_V0_1.json).

Primitive sources:
- shared reference offset (b), variance (4	ext{ nm}^2);
- gauge-A-specific error (e_A), variance (1	ext{ nm}^2);
- gauge-B-specific error (e_B), variance (1	ext{ nm}^2).

```text
Sigma_x = [[4, 0, 0],
           [0, 1, 0],
           [0, 0, 1]] nm²

y_A = b + e_A
y_B = b + e_B

A = [[1, 1, 0],
     [1, 0, 1]]
```

Therefore:

```text
Sigma_y = A * Sigma_x * transpose(A)
        = [[5, 4],
           [4, 5]] nm²

u_A = u_B = sqrt(5) nm
Corr(y_A, y_B) = 4 / 5 = 0.8
Var(y_A - y_B) = 5 + 5 - 2*4 = 2 nm²
```

The cross-output covariance of 4 nm² is entirely due to the shared reference. If it were discarded, the variance of the difference would be overstated as 10 nm². This is a synthetic analytical fixture, not physical gauge data.

## 3. V0.1 Rust contract

The new linear multi-output input binds:
- output measurand IDs in declared order;
- one shared output unit;
- ordered primitive source IDs, source units and common-cause IDs;
- a loading matrix A with one row per output and one column per source;
- a full covariance, separately evidenced independence declaration, or explicit UNKNOWN dependence;
- canonical input and report digests.

V0.1 restricts every source and output to the same unit. Explicit unit conversion and dimensionful loading coefficients are deferred; incompatible units reject rather than being coerced.

The evaluator:
1. validates the exact manifests, units, dimensions and finite coefficients;
2. resolves and validates the primitive covariance using the MEUB pivoted PSD check;
3. computes A Sigma_x and Sigma_y;
4. validates joint output covariance and marginal variances;
5. reports standard uncertainty for each output and signed per-output source contributions;
6. returns INDETERMINATE when dependence is unknown;
7. independently replays the complete report from the input digest.

The output covariance retains physical units of nm² for this fixture. Evidence hashes bind supplied bytes; they do not authenticate a source or qualify a physical measurement.

## 4. Required benchmarks

- Shared-reference cross-output known answer.
- Non-diagonal primitive source covariance.
- Positive and negative cross-output covariance.
- Singular PSD input and asymmetric/non-PSD negative controls.
- Output/source permutation invariance when manifests and A are permuted consistently.
- Source contribution reconstruction of each marginal output variance.
- Duplicate output/source IDs, incompatible units and malformed loading dimensions.
- UNKNOWN dependence and report tampering.
- Joint decision examples where ignoring off-diagonal covariance reverses a conformity/guard-band conclusion.

## 5. Claim limits

This is linear second-moment propagation in one declared unit. It does not establish Gaussianity, tail probabilities, nonlinear measurement-model validity, physical covariance estimates, certificate authenticity, traceability, product conformity or process authority. JCGM alignment is a design reference, not a formal conformity claim.

## 6. Next increments

1. Full cross-unit dimensional loadings and explicit conversion provenance.
2. Multiple nonlinear measurement models with JCGM 100 Amendment 1:2026 treatment.
3. Seeded Monte Carlo propagation with shared latent draws (JCGM 101).
4. Joint conformity/decision-risk evaluation (JCGM 106).
5. Bitemporal requalification of joint covariance inputs after shared calibration/reference changes.
