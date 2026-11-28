# CMAQ-066 — Multivariate dependence-only paired monitoring

Status: **synthetic DGP and generator tests implemented; detector integration and confirmatory qualification pending**.

## Objective

Generate vector-valued paired streams `(Z_t, X_t, Y_t)` under the direct conditional paired-equality null

```
Law(X_t | F_(t-1), Z_t) = Law(Y_t | F_(t-1), Z_t)
```

and alternatives where each coordinate of X and Y has the same standard-normal marginal, but their *joint dependence structure* differs.

This isolates a blind spot in any workflow that only evaluates one-dimensional response marginals. It does not imply marginal testing is invalid for marginal-shift alternatives.

## Existing components reused

- C059 `paired_stream_seed`: exact V1 arm-independent stream seed contract.
- C051: bounded previsible response/context Fourier portfolio, already vector-map capable.
- C063: frozen manifest, guarantee-class separation and run-plan identities when its integration branch is available.
- C060/C062/C064: future sparse, localized and adaptive-compute comparisons.

This crate is a DGP and external benchmark adapter. It does not implement a new e-process, alpha allocator or detector.

## Executable DGPs

- `EqualConditionalJointNull`: X and Y use the same predictable context-dependent Gaussian dependence law.
- `GaussianCopulaShift`: every response coordinate remains N(0,1); after the change point, Y acquires a common-factor correlation while X remains at the baseline correlation.
- `SparseBlockCopulaShift`: only registered disjoint coordinate pairs acquire dependence; every coordinate remains N(0,1).
- `SignedCopulaShift`: a signed common-factor pattern changes dependence without changing coordinate marginals.
- `ContextualGaussianCopulaShift`: the dependence-only shift occurs only when a pre-pair covariate crosses a registered threshold.

For nonnegative rho, the one-factor construction is:

```
R_i = sqrt(rho) * G + sqrt(1-rho) * epsilon_i
```

where G and epsilon_i are independent standard normals. Therefore every R_i is exactly standard normal while off-diagonal dependence changes. The signed construction multiplies G by a fixed coordinate sign. Sparse blocks use one factor per active pair and independent residuals.

The tests use empirical moments/covariances only as implementation diagnostics. The guarantee comes from the analytic marginal construction; finite-sample mean/variance similarity is not a proof of marginal equality.

## Run

```bash
cargo test --manifest-path research/cmaq-066/Cargo.toml --locked
cargo run --release --manifest-path research/cmaq-066/Cargo.toml --locked --bin copula_probe
```

The probe emits stream seed, scenario-configuration digest, stream digest and coordinate marginal/covariance diagnostics for a small set of DGPs. It also sends the same vector pairs through C059's existing SCPT implementation with a fixed bandwidth of sqrt(p), recording first alarm and final log e-value. That SCPT invocation verifies vector-response API/stream wiring only: it is not the separately calibrated matched-bandwidth power comparison, and its short 256-step horizon is not a qualification tranche.

## Next detector integration

Use C051 `RepresentationEPortfolio` with:
- one joint response Fourier map over R^p;
- a fixed context Fourier map over Z;
- a registered bounded product feature target;
- identical vector unary transform applied to X and Y.

As a contrast, run p per-coordinate C051 marginal portfolios with a frozen alpha allocation. On a dependence-only alternative, all p marginal hypotheses remain null while the joint vector law differs. The primary claim to test is a measurable joint-vs-marginal detection gap, with both arms at correctly declared guarantee classes and matched streams.

Next extensions:
1. integrate the joint and per-coordinate C051 portfolios into the same matched runner;
2. generalize the C059 vector-response SCPT runner and measure response-kernel and KNN costs;
3. add t-copula tail dependence and higher-order parity alternatives;
4. register response dimension, context dimension, scenario configuration, map inventory and exact seeds in C063;
5. run the complete 10,000-null / 5,000-alternative confirmatory grid.

No SOTA, novelty, calibration or deployment claim is made by the DGP implementation.
