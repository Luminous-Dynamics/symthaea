# Occupancy-aware calibration sample allocation

**Status:** synthetic allocation benchmark, 2026-12-18.
Script: \`scripts/occupancy_aware_calibration_allocation.py\`.

## Decision problem

For a predeclared family of categorical transition rows \(s\), a finite
planning horizon and a conservative reference occupancy weight \(w_s\),
choose sample counts \(n_s\) to minimize the occupancy-weighted confidence
radius under a fixed total calibration budget:
\[
\min_{n_s\geq n_{\min},\ \sum_s n_s=N}
\sum_s w_s \rho_s(n_s).
\]
Here \(\rho_s(n)\) is the simultaneous Weissman/Bonferroni TV radius for
outcome alphabet size k, family size M and family alpha \(\alpha\):
\[
\rho_s(n)=
\sqrt{\frac{\log((2^k-2)M/\alpha)}{2n}}.
\]

For equal per-sample acquisition cost, this objective is separable and its
one-sample marginal reduction decreases as \(n_s\) grows. A greedy allocation
that repeatedly gives the next sample to the row with largest
\(w_s[\rho_s(n_s)-\rho_s(n_s+1)]\) is therefore optimal for the integer
allocation problem. The script compares the greedy result with exhaustive
enumeration on a small three-row budget to verify the implementation.

## Graph and occupancy weights

The synthetic reference graph has four calibrated nonterminal rows:
- S: common initial state;
- M: moderately visited continuation;
- B: rare branch;
- C: state reached through B.

The horizon is ten transitions. The cumulative reference occupancy weights
are:
- S: 1.0000;
- M: 0.11428;
- B: 0.01579;
- C: 0.01579.

The outcome alphabet contains six states, family size is four rows, and
family-wise alpha is 0.05. A 50-sample minimum is enforced for each row.

These are exact oracle occupancies in this synthetic design experiment.
A deployment allocator must use conservative upper occupancy weights from
the verified finite-state occupancy-envelope pipeline. Using optimistic or
unverified weights could under-sample a state whose true occupancy is larger.

## Sample-budget results

| Total budget | Equal allocation S/M/B/C | Occupancy-aware S/M/B/C | Equal weighted TV bound | Occupancy-aware weighted bound | Reduction |
|---:|---|---|---:|---:|---:|
| 1,000 | 250 / 250 / 250 / 250 | 728 / 172 / 50 / 50 | 0.14948 | 0.10363 | 30.67% |
| 5,000 | 1,250 / 1,250 / 1,250 / 1,250 | 3,673 / 865 / 231 / 231 | 0.06685 | 0.04634 | 30.69% |
| 10,000 | 2,500 / 2,500 / 2,500 / 2,500 | 7,346 / 1,730 / 462 / 462 | 0.04727 | 0.03276 | 30.69% |
| 50,000 | 12,500 / 12,500 / 12,500 / 12,500 | 36,727 / 8,649 / 2,312 / 2,312 | 0.02114 | 0.01465 | 30.69% |

The occupancy-aware allocation deliberately has a *larger unweighted sum* of
row radii than equal allocation. It is optimizing a different objective:
the contribution to the finite-horizon path-law bound under the reference
occupancy. This is appropriate only when the occupancy weights are valid
upper bounds and the decision concerns the declared finite horizon.

## Statistical coverage check

At the 10,000-sample budget, 300 independent calibration replications were
generated from each true row. Both equal and occupancy-aware allocations
covered all four rows simultaneously in 300/300 observed replications using
the row-wise Weissman bounds and the predeclared four-row family.

This does not prove 100% population coverage; the finite-sample guarantee is
the Weissman/Bonferroni result under its categorical sampling assumptions.
The 300/300 outcome is a reproducibility check only.

## Prior-art and practical boundary

Occupancy-aware sample allocation is closely related to active model
identification and state-action occupancy-weighted model error in model-based
RL. The greedy allocation rule for a separable concave objective is standard
discrete resource allocation, not a new theorem. The candidate RTL-specific
integration is to allocate calibration samples against a verified
state-conditioned occupancy envelope while retaining the complete
destination/time/NEVER transition law and provenance across every row.

## Next experiment

Replace oracle weights by occupancy upper envelopes from
\`verify_branching_occupancy_composition.py\`; quantify how envelope
conservatism changes the allocation and sample budget. Compare with:
- equal per-state sampling;
- uniform worst-row confidence allocation;
- active system identification / value-of-information sampling;
- robust occupancy-measure optimization; and
- direct MDP-value confidence sequences.

Measure task success, false-safe rate, sample count, weighted certificate
width, unweighted diagnostic width, time to certification, memory, and
compute. Add heterogeneous sample cost, adaptive candidate addition and
calibration drift only with corresponding confidence-family alpha control.
