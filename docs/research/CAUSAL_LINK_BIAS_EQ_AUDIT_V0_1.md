# CAUSAL-LINK-BIAS-001 — independent equation audit v0.1

Date: 2026-12-17  
Evidence class: FINITE_CHECK  
Disposition: UNRESOLVED_TABLE_RECONCILIATION

This audit advances [Symthaea #11167](https://github.com/Luminous-Dynamics/symthaea/issues/11167) without claiming to solve it. At rho=128000, T=1, the finite-cone Eq. (17) mean proper-time expression was evaluated through Milne/hyperbolic-volume and Cartesian radial-slice coordinate formulations. The maximum observed coordinate-path difference is approximately 1.1e-10.

| Spacetime | Eq. 17 mean | Table I theory | Relative difference |
|---|---:|---:|---:|
| 1+1 | 0.8444863226 | 0.8332 | +1.355% |
| 2+1 | 0.7348663602 | 0.7290 | +0.805% |
| 3+1 | 0.6881282865 | 0.6807 | +1.091% |

A separate Eq. (9) radial integration gives root-link means 13.0301, 341.2524, 2707.9354, compared with Table I 10.257, 130.60, 651.42. This is a new audit flag and remains unconfirmed by direct Monte Carlo at the paper's stated parameters.

## Validation performed

- 9 standard-library tests passed with python -m unittest -v.
- 9 tests passed with python -m pytest -q.
- python -m compileall -q . passed.
- Repeated results generation was byte-identical.
- Eq. (9) at d=2, rho=2, T=4 reproduces the local finite reference 26.9252355703 within 1e-7.

## What this does not establish

- It does not reproduce Table I.
- It does not establish the preprint is wrong.
- It does not include a high-density interval-emptiness Monte Carlo.
- It does not establish an infrared/continuum double-scaling limit.
- It is floating-point quadrature, not a formal interval proof.

The next step is a separate direct interval-emptiness Monte Carlo in all three dimensions, followed by explicit reconciliation of root selection, density and volume conventions, angular multiplicity, and the reported statistic.
