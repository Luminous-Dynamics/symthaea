# CAUSAL-LINK-BIAS-001 — finite-cone equation audit v0.1

**Disposition: UNRESOLVED_TABLE_RECONCILIATION.** This is a finite numerical quadrature audit, not a reproduction of the full causal-set paper.

This dependency-free Python reference evaluates the finite-cone Eq. (17) mean dimensionless proper time in spatial dimensions d=1,2,3 using two coordinate formulations: (1) Milne coordinates with the hyperbolic-ball volume factor, and (2) a Cartesian radial-slice transformation at fixed proper time. It separately integrates the Eq. (9) expected root-link count.

## Existing research ownership

This work advances Symthaea issue [#11167](https://github.com/Luminous-Dynamics/symthaea/issues/11167). The issue already records an unresolved Eq. (17)/Table I mean-tau discrepancy. This PR adds an executable independent-coordinate audit and tests. It does not create another causal-set simulator, general graph engine, or continuum-limit claim.

## Run

```bash
python -m unittest -v test_causal_link_bias_audit.py
python causal_link_bias_audit.py --rho 128000 --T 1 --out results.json
```

Only the Python standard library is required.

## Eq. (17) results at rho=128000, T=1

| Spacetime | Eq. 17 Milne | Eq. 17 Cartesian | Table I theory | Relative difference |
|---|---:|---:|---:|---:|
| 1+1 | 0.8444863226 | 0.8444863227 | 0.8332 | +1.355% |
| 2+1 | 0.7348663602 | 0.7348663602 | 0.7290 | +0.805% |
| 3+1 | 0.6881282865 | 0.6881282864 | 0.6807 | +1.091% |

The two coordinate paths agree to below 1.1e-10 in this floating-point implementation. They do not reproduce the printed Table I mean-proper-time theory values.

## Eq. (9) root-link accounting audit

The independent radial integral gives expected root-link means approximately 13.0301, 341.2524 and 2707.9354 in 1+1, 2+1 and 3+1 dimensions.

The paper's simulation section also reports aggregate root-link totals and run counts: 65,953/5,000, 137,512/400 and 673,778/250. Those imply empirical means per run of 13.1906, 343.7800 and 2,695.1120. These aggregate-derived means are close to the Eq. (9) integral (relative differences +1.23%, +0.74%, and -0.47%).

However, Table I reports mean-degree simulation/theory entries 10.191/10.257, 131.28/130.60, and 655.11/651.42. The Table I simulation entries do not equal the aggregate totals divided by the stated run counts, and the Table I theory entries do not match this direct Eq. (9) integral.

This is now a specific source-accounting question: what precisely is the statistic denoted by k-bar sub T in Table I, and how does it relate to the aggregate root-link totals? Possible explanations include an omitted normalization, a different root/sample convention, a transcription issue, or a prose/table mismatch. None is selected here.

For comparison, evaluating the paper's Eq. (24) product-window expression at mu=0.6, eta=0.9 and a root at the origin gives approximately 7.06, 34.41 and 80.91 for d=1,2,3. These are not the Table I mean-degree values either.

This discrepancy does not refute the paper's central sampling-bias result. Its proper-time distribution result is separate and should be evaluated independently. The accounting mismatch must remain open until the definitions and source convention are reconciled.

The d=2, rho=2, T=4 Eq. (9) result matches the existing finite reference value 26.9252355703; this is a local consistency check, not high-density validation.

## Validation and claim ceiling

- 9 standard-library unit tests pass under unittest and pytest.
- Python compileall passes.
- A repeated results generation is byte-identical.
- The script and output include SHA-256 digests.
- No Poisson Monte Carlo at the paper's high-density parameters is run here.
- No asymptotic or continuum limit is established.
- Adaptive floating-point quadrature is not interval-arithmetic proof.
- Both Table I discrepancies remain unresolved.

Next gate: an independently maintained direct interval-emptiness Poisson Monte Carlo in d=1,2,3, then convention-by-convention reconciliation of root location, rho, T, angular multiplicity, run-count accounting and the exact reported statistic. Do not treat the Table I numbers as golden oracles until reconciled.
