# CAUSAL-LINK-BIAS-001 — independent equation, source-accounting and direct Monte Carlo audit v0.3

Date: 2026-12-17  
Evidence classes: FINITE_CHECK + SIMULATION  
Disposition: UNRESOLVED_TABLE_RECONCILIATION

This audit advances [Symthaea #11167](https://github.com/Luminous-Dynamics/symthaea/issues/11167). It combines independent finite-cone quadrature with a separate direct interval-emptiness Poisson sprinkling at lower density.

## Eq. (17): coordinate-independent finite quadrature

At rho=128000, T=1, the Eq. (17) mean proper-time expression was evaluated through Milne/hyperbolic-volume and Cartesian radial-slice coordinate formulations. They agree to below 1.1e-10 in the floating-point implementation, but do not reproduce the Table I theory values.

| Spacetime | Eq. 17 mean | Table I theory | Relative difference |
|---|---:|---:|---:|
| 1+1 | 0.8444863226 | 0.8332 | +1.355% |
| 2+1 | 0.7348663602 | 0.7290 | +0.805% |
| 3+1 | 0.6881282865 | 0.6807 | +1.091% |

## Direct interval-emptiness Monte Carlo

A separate sampler generates a Poisson point process in the finite future cone and identifies links by directly testing whether the open Alexandrov interval between the origin and each candidate contains another point. The analytical link probability is not used as the link-acceptance rule.

Run: rho=1000, T=1, 300 independent sprinklings per dimension, seed base 20261217, roughly 1,000 points per sprinkling. Uncertainty intervals resample whole sprinklings as clusters.

| Spacetime | Observed root links/run | Eq. 9 expected | Relative difference | Observed mean hat-tau | Eq. 17 mean | Cluster bootstrap 95% |
|---|---:|---:|---:|---:|---:|---:|
| 1+1 | 8.1433 | 8.1771 | -0.413% | 0.84215 | 0.81966 | [0.80883, 0.87474] |
| 2+1 | 60.7133 | 61.3004 | -0.958% | 0.71893 | 0.71833 | [0.71052, 0.72788] |
| 3+1 | 210.3667 | 212.7932 | -1.140% | 0.66288 | 0.66504 | [0.65748, 0.66818] |

The predicted Eq. 17 mean lies inside the cluster-bootstrap 95% interval in all three dimensions. The direct Eq. 9 mean link counts differ from theory by roughly 0.4–1.2%. This is a finite lower-density cross-check—not a reproduction of the paper's rho=128000 run and not a continuum-limit result.

The independent 1+1D null-coordinate oracle agrees with the Cartesian interval predicate on 50 deterministic sampled fixtures. A further metamorphic test verifies that the link mask remains invariant under boosts along one spatial axis at rapidities 0.5, 1, 2 and 4 in d=1,2,3.

## Eq. (9): source-accounting discrepancy

Our Eq. (9) radial integral gives root-link means about 13.0301, 341.2524 and 2707.9354.

The paper's simulation prose reports aggregate root-link totals and runs:
- 65,953 / 5,000 = 13.1906 per run (1+1);
- 137,512 / 400 = 343.7800 per run (2+1);
- 673,778 / 250 = 2,695.1120 per run (3+1).

Those aggregate-derived means are close to the Eq. (9) integrals (+1.23%, +0.74%, -0.47%).

However, Table I's mean-degree simulation/theory entries are 10.191/10.257, 131.28/130.60, and 655.11/651.42. The simulation entries do not equal the prose totals divided by run counts, and the table theory entries do not match the direct Eq. (9) integrals.

The precise definition of the Table I statistic, root/sample convention, possible omitted normalization, and relationship between prose totals and table entries still require reconciliation with the authors' implementation/data. A transcription or reporting mismatch is possible; no explanation is selected here. This does not refute the paper's central sampling-bias result. The proper-time distribution and the reported degree statistic must remain separate claims.

Eq. (24), evaluated at mu=0.6, eta=0.9 with a root at the origin, gives approximately 7.06, 34.41 and 80.91 retained future links for d=1,2,3; these values also differ from Table I's mean-degree values.

## Reproducibility

- 17 local unit tests pass under unittest and pytest.
- Python compileall passes.
- A 300-run-per-dimension direct Monte Carlo receipt is committed alongside the code.
- Analytic dependency SHA-256: 19e38a6e48693bd504b333a48fb8a6408ed3b08b71c7fe39585c13753ce8f75a. Direct-MC source SHA-256: 5194d1bf433f7931ae1acbdc33e30b7dc1f2ea366ea78f8bdd410dbc4885d80f.
- Result JSON SHA-256: c0e1b62b16192dface6268e8ca65e932b5846fd67f6f9a8d64abeef049959a07.
- The direct MC script needs NumPy; the analytical quadrature script needs only the standard library.

## Claim ceiling and next gates

This does not reproduce Table I or establish the preprint is wrong. It does not run high-density direct MC at rho=128000, establish an infrared/continuum limit, or provide interval-arithmetic certification. The link detector uses a floating-point near-null margin.

Next: run an independently implemented direct interval-emptiness simulation at the paper's density with a predeclared convergence plan; reconstruct the exact Table I statistic and code/data pipeline; then check limit-order and regulator-path sensitivity. Keep raw link counts, root-degree estimates, finite-window statistics and proper-time statistics distinct until their relation is formally established.


## High-density 1+1D independent direct simulation — 17 December 2026

A specialized null-coordinate dominance detector was added for the 1+1D finite cone. In null coordinates (u=t+x), (v=t-x), a candidate event (q) is linked to the origin exactly when no other sprinkled event has both (u_p<u_q) and (v_p<v_q). Sorting by (u) and maintaining the prefix minimum of (v) gives an (O(N\log N)) direct interval-emptiness query. This is not an analytic link-probability acceptance test.

Run: `rho=128000`, `T=1`, 500 independent Poisson sprinklings, seed base `20261220`, 3,000 cluster-bootstrap resamples.

| Quantity | Result |
|---|---:|
| Total sprinkled events | 63,996,544 |
| Mean events / run | 127,993.088 |
| Total root links | 6,491 |
| Observed root links / run | 12.982 |
| Cluster-bootstrap 95% interval | [12.704, 13.266] |
| Eq. 9 radial integral | 13.03014 |
| Relative observed-vs-Eq. 9 difference | -0.369% |
| Observed link-weighted mean (hat{\tau}) | 0.831674 |
| Cluster-bootstrap 95% interval for mean (hat{\tau}) | [0.814195, 0.849933] |
| Eq. 17 finite-cone mean (hat{\tau}) | 0.844486 |

The Eq. 17 mean lies inside the cluster-bootstrap interval; the observed root-link count is within 0.37% of the independent Eq. 9 integral. The local run completed in 9.8 seconds. This is a finite simulation at paper density in **1+1D only**; it is not a d=2 or d=3 high-density replication, not a 5,000-run reproduction, and not an asymptotic/continuum-limit result.

This raw root-link mean also sits near the paper's prose total/run figure (65,953 / 5,000 = 13.1906), and not near the Table I simulation mean-degree entry (10.191). This reinforces the need to identify the exact statistic and root convention used for Table I. It does not show the paper's underlying finite-cone sampling-bias result is false.

Reproduction command:

```bash
python direct_interval_mc_1d_fast.py --rho 128000 --T 1 --runs 500 --seed 20261220 --bootstrap-reps 3000 --out direct_interval_mc_1d_rho128000_runs500_seed20261220.json
```

The committed compact summary is `tools/causal_link_bias_audit/direct_interval_mc_1d_rho128000_runs500_seed20261220_summary.json`. The full 73,384-byte per-run JSON is deterministically regenerated by the command above; its SHA-256 is `3a5cee3e02bae25f61a6b348035ef775c2e3e9d5b4acdc15f58c41f9ee5efdc7`. Fast detector source SHA-256: `d7621f271b453f922a349a73f52dbd6b286ee4779875144f93f3623d6865e159`.

Five added tests compare the optimized detector against the independent Cartesian brute-force oracle on 100 seeded Poisson samples, test Lorentz-boost invariance, strict-u tie handling, input validation and deterministic replay.