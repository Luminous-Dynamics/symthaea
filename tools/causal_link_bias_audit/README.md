# CAUSAL-LINK-BIAS-001 — finite-cone equation audit v0.1

**Disposition: \`UNRESOLVED_TABLE_RECONCILIATION\`.** This is a finite numerical quadrature audit, not a reproduction of the full causal-set paper.

This dependency-free Python reference evaluates the finite-cone Eq. (17) mean dimensionless proper time in spatial dimensions \`d=1,2,3\` using two coordinate formulations: (1) Milne coordinates with the hyperbolic-ball volume factor, and (2) a Cartesian radial-slice transformation at fixed proper time. It separately integrates the Eq. (9) expected root-link count.

## Existing research ownership

This work advances Symthaea issue [#11167](https://github.com/Luminous-Dynamics/symthaea/issues/11167). The issue already records an unresolved Eq. (17)/Table I mean-\`tau\` discrepancy. This PR adds an executable independent-coordinate audit and tests. It does not create another causal-set simulator, general graph engine, or continuum-limit claim.

## Run

\`\`\`bash
python -m unittest -v test_causal_link_bias_audit.py
python causal_link_bias_audit.py --rho 128000 --T 1 --out results.json
\`\`\`

Only the Python standard library is required.

## Results at \`rho=128000\`, \`T=1\`

| Spacetime | Eq. 17 Milne | Eq. 17 Cartesian | Table I theory | Relative difference |
|---|---:|---:|---:|---:|
| 1+1 | 0.8444863226 | 0.8444863227 | 0.8332 | +1.355% |
| 2+1 | 0.7348663602 | 0.7348663602 | 0.7290 | +0.805% |
| 3+1 | 0.6881282865 | 0.6881282864 | 0.6807 | +1.091% |

The two coordinate paths agree to below \`1.1e-10\` in this floating-point implementation. They do **not** reproduce the printed Table I mean-proper-time theory values.

The Eq. (9) radial integral gives expected root-link means about 13.0301, 341.2524 and 2707.9354, compared with 10.257, 130.60 and 651.42 in the table. This is a formula-audit lead, not proof of an error in the paper: root convention, density/volume normalization, angular multiplicity and the meaning of the reported statistic still need reconciliation.

The \`d=2\`, \`rho=2\`, \`T=4\` Eq. (9) result matches the existing finite reference value \`26.9252355703\`; this is a local consistency check, not high-density validation.

## Validation and claim ceiling

- 9 standard-library unit tests pass under \`unittest\` and \`pytest\`.
- Python compileall passes.
- A repeated \`results.json\` generation is byte-identical.
- The script and output include SHA-256 digests.
- No Poisson Monte Carlo at the paper's high-density parameters is run here.
- No asymptotic or continuum limit is established.
- Adaptive floating-point quadrature is not interval-arithmetic proof.
- The Table I mismatch remains explicitly unresolved.

Next gate: an independently maintained direct interval-emptiness Poisson Monte Carlo in \`d=1,2,3\`, then convention-by-convention reconciliation of root location, \`rho\`, \`T\`, angular multiplicity and reported statistic. Do not treat the Table I numbers as golden oracles until reconciled.
