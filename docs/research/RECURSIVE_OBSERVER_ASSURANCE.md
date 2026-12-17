# Recursive Observer Assurance: finite-horizon first-return profiles

**Status:** bounded implementation proposal for Symthaea's Markov layer. Rust and CI qualification remain pending until the branch runs through the repository's Nix toolchain.

## Why this belongs in Symthaea

The existing symthaea-markov crate provides DTMC evolution and absorbing-chain analysis. RAE explores observer-relative traces, temporal traces, support-robust quotients, and recursive changes of observer. This contribution adds one small, reusable operation to the existing Markov foundation rather than duplicating another Markov implementation.

It does not claim to implement Hoffman's full recursive policy/meta-policy semantics.

## Semantics

Let P be a row-stochastic transition matrix, A a non-empty observer window, and H = S \ A its complement.

For each starting observer state:
- R_t[i,j] is the probability that the first return to A occurs exactly at step t, at observer state j.
- u_t[i] is the probability that the process is still in H after t steps.

The recurrence is:

    R_1 = P_AA
    M_1 = P_AH
    R_t = M_(t-1) P_HA
    M_t = M_(t-1) P_HH     (t >= 2)
    u_t = row_sums(M_t)

For every starting state i and every finite prefix T:

    sum(t=1..T) sum(j in A) R_t[i,j] + u_T[i] = 1

up to floating-point error and the input row-sum tolerance.

## Critical interpretation rule

u_T means **not yet returned by horizon T**. It combines late-return paths with paths in hidden recurrent classes that never return. It is not permanent escape probability. The implementation does not renormalize returned probability mass.

This finite-horizon operation is defined even when the hidden submatrix has recurrent classes. An eventual first-return kernel is a separate operation: it requires hidden recurrent-class analysis and explicit accounting for non-returning probability.

## Complexity

For a = |A|, h = |H|, n = a+h, and horizon T, the direct dense recurrence costs O(T a h n) arithmetic and stores O(T a^2 + a h) values. Sparse operators, matrix-free execution, eventual-return analysis, and reward accumulation are future work.

## Validation plan

1. Rust unit tests: exact-step destinations, closed hidden classes, caller ordering, full-state windows, invalid inputs.
2. Independent exact-rational Python fixture.
3. Seeded exact-rational metamorphic tests under observer-order permutation and state relabeling.
4. Mass-conservation residuals are reported and never hidden by renormalization.
5. Later: sparse implementation benchmarked against the dense reference.

## Competitive positioning

This is a reference first-return operation, not a replacement for PRISM or Storm. It is not a new first-return theorem. Its value is a precise and reusable observer API integrated with Symthaea's existing Markov layer and RAE's broader assurance workflow.

Relevant external baselines:
- PRISM: https://www.prismmodelchecker.org/
- Storm: https://www.stormchecker.org/
- Arnoldi aggregation paper: https://arxiv.org/abs/2508.02078
- Information-theoretic reduction survey (2026): https://doi.org/10.1016/j.cosrev.2025.100802
