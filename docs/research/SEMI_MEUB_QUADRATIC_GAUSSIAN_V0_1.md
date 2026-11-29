# MEUB exact quadratic-Gaussian propagation v0.1

**Tracking issue:** [#14390](https://github.com/Luminous-Dynamics/symthaea/issues/14390)  
**Parent architecture:** [MEUB #14361](https://github.com/Luminous-Dynamics/symthaea/issues/14361)  
**Scalar/joint linear kernels:** [#14366](https://github.com/Luminous-Dynamics/symthaea/pull/14366), [#14386](https://github.com/Luminous-Dynamics/symthaea/pull/14386)  
**Status:** exact moments for an explicitly declared Gaussian input and quadratic measurement model; no general nonlinear or physical validity claim.

## 1. Scope

A linear model propagates `Sigma_y = A Sigma_x A^T`. Many semiconductor measurands are nonlinear functions of the primitive variables. The next step is not to claim a universal nonlinear uncertainty engine. It is to add a bounded model class with exact first-two-moment formulae and independently reproducible examples.

The supported model is:

```text
X ~ N(mu, Sigma)
Z = X - mu
Y_i = c_i + b_i^T Z + (1/2) Z^T H_i Z
```

where each `H_i` is symmetric.

For this declared model:

```text
E[Y_i] = c_i + (1/2) tr(H_i Sigma)

Cov(Y_i, Y_j) =
    b_i^T Sigma b_j
    + (1/2) tr(H_i Sigma H_j Sigma)
```

The linear/quadratic cross covariance is zero because a centred multivariate Gaussian has zero third central moments. This is exact for the declared quadratic/Gaussian model—not for arbitrary nonlinear functions or non-Gaussian source distributions.

## 2. Why this research increment matters

JCGM 100 Amendment 1:2026 specifically addresses nonlinearity in measurement models; JCGM 101 covers Monte Carlo propagation, JCGM 102 multiple output quantities, JCGM 106 uncertainty-aware conformity assessment and GUM-6 measurement-model development.

A staged approach is safer and more useful:
1. exact linear propagation;
2. exact quadratic moments under explicit Gaussian assumptions;
3. compare first-order linearization against the exact nonlinear result;
4. only then add Monte Carlo and broader distributions;
5. finally qualify the source distribution and physical measurement model with real evidence.

The current implementation uses the exact formula directly; it does not assume that Gaussianity has been physically established.

## 3. Frozen known answers

Machine-readable fixture: [SEMI_MEUB_QUADRATIC_GAUSSIAN_KNOWN_ANSWERS_V0_1.json](SEMI_MEUB_QUADRATIC_GAUSSIAN_KNOWN_ANSWERS_V0_1.json).

### 3.1 One-dimensional quadratic

```text
X ~ N(0, 4 nm²)
Y = 10 nm + 2 X + (1/2)(0.5 nm⁻¹) X²
```

Exact:
- mean: 11 nm;
- linear variance term: 16 nm²;
- quadratic variance term: 2 nm²;
- total variance: 18 nm²;
- standard uncertainty: sqrt(18) = 4.2426406871 nm.

First-order linearization at the mean gives variance 16 nm² and misses the 2 nm² curvature contribution (11.11% of the exact variance, or 12.5% relative to the linearized estimate).

### 3.2 Two correlated outputs

```text
Sigma = [[1, 0.3],
         [0.3, 4]] nm²

b1 = [1, 0.5]      b2 = [-0.2, 1.2]
H1 = [[0.2, 0.05], [0.05, 0.1]] nm⁻¹
H2 = [[0.1, -0.02], [-0.02, 0.3]] nm⁻¹
c = [3, 5] nm
```

Exact output means:

```text
[3.315, 5.644] nm
```

Exact joint output covariance:

```text
[[2.430025, 2.794960],
 [2.794960, 6.369736]] nm²
```

The off-diagonal covariance is essential. The two outputs share correlated primitive sources and both linear and quadratic terms contribute to their dependence.

## 4. Rust implementation

Module: `crates/domains/symthaea-semiconductor/src/benchmark/meub_quadratic_gaussian.rs`.

The new input binds:
- ordered primitive source identities, common-cause lineage, unit and means;
- full covariance/explicit independence/UNKNOWN dependence;
- explicit multivariate Gaussian model reference and digest;
- output constants, linear rows and symmetric Hessians;
- exact model and evidence input digest.

The output preserves:
- output mean vector;
- full joint covariance;
- marginal standard uncertainties;
- separate linear and quadratic covariance-contribution matrices;
- explicit Gaussian model declaration;
- false flags for physical Gaussianity validation, source issuer authentication and physical measurement qualification;
- deterministic output digest and independent replay.

V0.1 uses a single common unit. Linear coefficient rows are dimensionless and Hessian entries are expressed in inverse declared unit. An unknown Gaussian distribution declaration or unknown dependence returns INDETERMINATE. A digest binds bytes; it does not validate the physical distribution.

## 5. Tests and independent validation

Six authored Rust unit tests cover:
1. one-dimensional exact quadratic known answer;
2. two-output joint mean/covariance known answer;
3. `H=0` equivalence to the existing linear multi-output evaluator;
4. unknown Gaussianity and unknown dependence;
5. malformed Hessians, unit/dimension mismatch and report tampering;
6. source/output permutation invariance.

The independent numerical reference values were calculated directly from the analytical formulas. A separate seeded Monte Carlo comparison is a future diagnostic; it is not the exact authority for this bounded model class.

## 6. Next stages

1. Add independent high-precision / arbitrary-precision reference checks.
2. Add a seeded Monte Carlo convergence tournament against the exact quadratic Gaussian oracle.
3. Quantify first-order GUM linearization error as a function of curvature, coefficient scale and covariance.
4. Add non-Gaussian and empirical source distributions only with separately declared assumptions.
5. Extend units and nonlinear transforms to explicit directed measurement-model graphs.
6. Connect bitemporal calibration/reference revocation to the complete joint uncertainty dependency set.
7. Compose with JCGM 106-style decision rules only after the measurand, limits, losses and false-accept/reject risk are separately qualified.

## 7. Nonclaims

This is exact moment propagation for an explicitly Gaussian source vector and quadratic function. It does not establish that physical fab sensors or labels are Gaussian, calibrations are authentic, the supplied covariance is physically correct, the measurement model is complete, the true distribution has Gaussian tails, the output is conforming, or a process action is safe. It is not formal JCGM/ISO conformance, metrology accreditation or production control authority.
