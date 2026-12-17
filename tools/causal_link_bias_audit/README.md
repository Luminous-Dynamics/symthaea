# CAUSAL-LINK-BIAS-001 — finite-cone equation and Monte Carlo audit v0.2

**Disposition: UNRESOLVED_TABLE_RECONCILIATION.** This is an independent finite numerical audit and a lower-density direct sprinkling cross-check. It is not a reproduction of the paper's full high-density experiment.

This package contains:
1. A standard-library-only Eq. (17) finite-cone proper-time quadrature in d=1,2,3, implemented in Milne/hyperbolic-volume and Cartesian radial-slice coordinates.
2. A separate Eq. (9) expected root-link count integral.
3. A direct Poisson sprinkling and interval-emptiness implementation that does not use the analytic link probability to decide whether a candidate is linked.
4. A separate 1+1D null-coordinate oracle and Lorentz-boost invariance controls.

## Existing research ownership

This work advances Symthaea issue [#11167](https://github.com/Luminous-Dynamics/symthaea/issues/11167). It does not create another general causal-set engine, graph substrate, or continuum-limit claim.

## Run

The analytic quadrature and its unit tests use only the Python standard library. The direct sprinkling reference additionally requires NumPy.

\`\`\`bash
python -m unittest -v test_causal_link_bias_audit.py test_direct_interval_mc.py
python -m pytest -q test_causal_link_bias_audit.py test_direct_interval_mc.py
python direct_interval_mc.py --rho 1000 --T 1 --runs 300 --seed 20261217 --out direct_interval_mc_rho1000_T1_runs300_seed20261217.json
\`\`\`

## Eq. (17) finite-cone values at rho=128000, T=1

| Spacetime | Milne | Cartesian | Table I theory | Relative difference |
|---|---:|---:|---:|---:|
| 1+1 | 0.8444863226 | 0.8444863227 | 0.8332 | +1.355% |
| 2+1 | 0.7348663602 | 0.7348663602 | 0.7290 | +0.805% |
| 3+1 | 0.6881282865 | 0.6881282864 | 0.6807 | +1.091% |

The coordinate paths agree to below 1.1e-10 in this floating-point implementation. They do not reproduce the Table I finite-cone mean-proper-time theory values.

## Direct interval-emptiness Monte Carlo at rho=1000, T=1

The run contains 300 independent sprinklings per dimension, approximately 1,000 Poisson points per sprinkling. The link detector tests the open Alexandrov interval between the origin and each candidate for emptiness. It never uses the integrated link probability as its decision rule. The bootstrap resamples whole sprinklings, not individual links.

| Spacetime | Observed root links/run | Eq. 9 expected | Relative difference | Observed mean hat-tau | Eq. 17 mean | Cluster bootstrap 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| 1+1 | 8.1433 | 8.1771 | -0.413% | 0.84215 | 0.81966 | [0.80883, 0.87474] |
| 2+1 | 60.7133 | 61.3004 | -0.958% | 0.71893 | 0.71833 | [0.71052, 0.72788] |
| 3+1 | 210.3667 | 212.7932 | -1.140% | 0.66288 | 0.66504 | [0.65748, 0.66818] |

All three analytic Eq. 17 means fall inside the corresponding cluster-bootstrap 95% intervals. The analytic Eq. 9 root-link means are within about 1.2% of the direct Monte Carlo means. This is a finite, lower-density consistency check only; it is not the paper's rho=128000 experiment and it does not establish a continuum limit.

The direct detector also passes a separate 1+1D null-coordinate comparison. Its link mask is invariant under Lorentz boosts along one spatial axis for rapidities 0.5, 1, 2 and 4 in d=1,2,3, on the frozen sampled fixtures.

Machine-readable receipt: \`direct_interval_mc_rho1000_T1_runs300_seed20261217.json\`. Analytic dependency SHA-256: 19e38a6e48693bd504b333a48fb8a6408ed3b08b71c7fe39585c13753ce8f75a. Direct-MC source SHA-256: \`5194d1bf433f7931ae1acbdc33e30b7dc1f2ea366ea78f8bdd410dbc4885d80f\`. Receipt file SHA-256: \`c0e1b62b16192dface6268e8ca65e932b5846fd67f6f9a8d64abeef049959a07\`.

## Eq. (9) aggregate root-link accounting audit at paper parameters

Our Eq. (9) radial integral gives means about 13.0301, 341.2524 and 2707.9354.

The paper's prose reports aggregate root-link totals and run counts: 65,953/5,000, 137,512/400 and 673,778/250. Those imply per-run means of 13.1906, 343.7800 and 2,695.1120, close to the Eq. (9) integral (+1.23%, +0.74%, -0.47%).

However, Table I reports mean-degree simulation/theory entries of 10.191/10.257, 131.28/130.60 and 655.11/651.42. The Table I simulation entries do not equal the aggregate totals divided by the stated run counts, and the table theory entries do not match this direct Eq. (9) integral.

The exact meaning of the Table I statistic, root/sample convention, possible omitted normalization, and relationship between the prose totals and table entries remain unresolved. A transcription or presentation mismatch is possible, but no explanation is selected here. This does not refute the paper's central sampling-bias result; the proper-time distribution is a separate result and must be assessed separately.

For comparison, the paper's Eq. (24) product-window expression at mu=0.6, eta=0.9 and a root at the origin gives approximately 7.06, 34.41 and 80.91 retained future links in d=1,2,3; those values also differ from the Table I mean-degree entries.

## Validation and claim ceiling

- 17 local unit tests pass under \`unittest\` and \`pytest\`.
- Python \`compileall\` passes.
- The direct MC result is reproducible for fixed seeds.
- Whole-sprinkling cluster bootstrap is used for uncertainty intervals.
- The direct simulation is at rho=1000, not rho=128000.
- No high-density Monte Carlo reproduction is claimed.
- No asymptotic/continuum limit is established.
- The quadrature remains floating-point, not interval-arithmetic proof.
- Both Table I discrepancies remain explicitly unresolved.

Next gate: scale independent direct interval-emptiness Monte Carlo to the paper's density, separately increase run counts, compare the exact reported Table I statistic rather than assuming it is the raw root-link count, and reconcile the prose/table accounting against author code or data. Do not tune coefficients or silently relabel statistics to force a match.


## High-density 1+1D direct interval-emptiness simulation

A specialized null-coordinate detector makes the 1+1D root-link query scalable to the paper's density without evaluating all candidate/intermediate pairs. For null coordinates (u=t+x), (v=t-x), an event (p) is in the open interval ((0,q)) iff both (u_p<u_q) and (v_p<v_q). Sorting by (u) and maintaining the prefix minimum of (v) therefore gives a direct (O(N\log N)) interval-emptiness oracle. It does not use the analytic link probability as the link acceptance rule.

Run command:

```bash
python direct_interval_mc_1d_fast.py --rho 128000 --T 1 --runs 500 --seed 20261220 --bootstrap-reps 3000 --out direct_interval_mc_1d_rho128000_runs500_seed20261220.json
```

Result: 500 independent sprinklings, 63,996,544 points in total (mean 127,993.088 per run), 6,491 root links. The observed mean is **12.982 links/run** (cluster-bootstrap 95% interval [12.704, 13.266]); the Eq. 9 independent integral is **13.03014**, a -0.369% difference. The link-weighted observed mean dimensionless proper time is **0.831674** (cluster-bootstrap 95% interval [0.814195, 0.849933]); the Eq. 17 value **0.844486** lies inside this interval.

The local run completed in 9.8 seconds on the recorded development environment. This is a finite 1+1D simulation at the paper's density, not a d=2 or d=3 reproduction, not a multi-thousand-run reproduction, and not a continuum-limit result.

The 1+1D raw root-link count is consistent with Eq. 9 and the paper's prose aggregate total/run count (65,953 / 5,000 = 13.1906) within the simulated interval. It is not consistent with the Table I mean-degree simulation value (10.191). This strengthens the need to reconcile what statistic Table I is reporting; it does not establish that the paper's underlying physical conclusion is false.

Machine-readable compact summary: `direct_interval_mc_1d_rho128000_runs500_seed20261220_summary.json`. The unabridged per-run receipt can be regenerated with the command above; its SHA-256 is `3a5cee3e02bae25f61a6b348035ef775c2e3e9d5b4acdc15f58c41f9ee5efdc7`. Source SHA-256: `d7621f271b453f922a349a73f52dbd6b286ee4779875144f93f3623d6865e159`.

Tests: `test_direct_interval_mc_1d_fast.py` checks parity with the Cartesian brute-force oracle over 100 seeded Poisson samples, Lorentz boost invariance, strict-u tie handling, empty/shape validation and deterministic receipts.