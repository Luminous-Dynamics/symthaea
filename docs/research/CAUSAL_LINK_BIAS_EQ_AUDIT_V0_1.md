# CAUSAL-LINK-BIAS-001 — independent equation and source-accounting audit v0.2

Date: 2026-12-17  
Evidence class: FINITE_CHECK  
Disposition: UNRESOLVED_TABLE_RECONCILIATION

This audit advances [Symthaea #11167](https://github.com/Luminous-Dynamics/symthaea/issues/11167) without claiming to solve it. At rho=128000, T=1, the finite-cone Eq. (17) mean proper-time expression was evaluated through Milne/hyperbolic-volume and Cartesian radial-slice coordinate formulations. The maximum observed coordinate-path difference is approximately 1.1e-10.

## Eq. (17): two coordinate paths

| Spacetime | Eq. 17 mean | Table I theory | Relative difference |
|---|---:|---:|---:|
| 1+1 | 0.8444863226 | 0.8332 | +1.355% |
| 2+1 | 0.7348663602 | 0.7290 | +0.805% |
| 3+1 | 0.6881282865 | 0.6807 | +1.091% |

The Milne and Cartesian radial-slice integrations agree to below approximately 1.1e-10. They do not reproduce the printed Table I finite-cone mean-proper-time theory values.

## Eq. (9): aggregate root-link accounting

Our Eq. (9) radial integral gives root-link means about 13.0301, 341.2524 and 2707.9354.

The paper's simulation text reports aggregate root-link totals and the corresponding number of independent sprinklings:
- 65,953 links / 5,000 runs = 13.1906 per run (1+1);
- 137,512 links / 400 runs = 343.7800 per run (2+1);
- 673,778 links / 250 runs = 2,695.1120 per run (3+1).

Those aggregate-derived means are close to the Eq. (9) integrals (+1.23%, +0.74%, and -0.47%).

However, Table I's mean-degree simulation/theory entries are 10.191/10.257, 131.28/130.60, and 655.11/651.42. These are not the aggregate totals divided by run counts, and the table theory entries do not match our direct Eq. (9) integrals.

This is a more specific accounting discrepancy than the earlier formula-only flag. The definition of k-bar sub T, root/sample convention, possible omitted normalization, and relationship between prose totals and table entries must be checked against the authors' exact data/reproduction script. A transcription or presentation mismatch is possible. No explanation is selected here.

For comparison, Eq. (24) evaluated at mu=0.6, eta=0.9 and a root at the origin gives approximately 7.06, 34.41 and 80.91 retained future links for d=1,2,3; these also are not the Table I mean-degree values.

This does not refute the central sampling-bias result. The proper-time distribution result is distinct and needs its own assessment. The source-accounting mismatch remains unresolved.

## Validation performed

- 9 standard-library tests passed with python -m unittest -v.
- 9 tests passed with python -m pytest -q.
- python -m compileall -q . passed.
- Repeated results generation was byte-identical.
- Eq. (9) at d=2, rho=2, T=4 reproduces the local finite reference 26.9252355703 within 1e-7.

## What this does not establish

- It does not reproduce Table I.
- It does not establish the preprint is wrong.
- It does not include high-density interval-emptiness Monte Carlo at the paper's parameters.
- It does not establish an infrared/continuum limit.
- It is floating-point quadrature, not an interval-arithmetic proof.

The next step is to obtain/reconstruct the exact Table I statistic and data pipeline, then implement separate direct interval-emptiness Poisson Monte Carlo in d=1,2,3 and reconcile root count totals. Keep the aggregate link count, root-degree mean, and Table I estimator as separate named quantities until their relation is established.
