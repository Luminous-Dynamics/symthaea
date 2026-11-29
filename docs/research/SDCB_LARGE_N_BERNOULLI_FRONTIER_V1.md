# SDCB large-n Bernoulli frontier: arbitrary-precision independent verifier

**Status:** standalone Rust reference, harness, JSON checkpoint manifest and derivation authored on the existing #14310 branch. Rust compilation and hosted CI remain pending.

## Why a separate reference is necessary

The existing #14310 exact-rational source uses i128 fractions and searches only through n=20. The added radius-interval manifest reaches n=3,864, and its exact probability fractions exceed i128 by many orders of magnitude. Increasing max_n in the existing source would be incorrect: the arithmetic contract would overflow.

This independent verifier uses a base-1e9 arbitrary-precision unsigned integer. It does not change the existing small-n induction implementation and does not generate a large-n anytime process.

## Exact computation

For a Bernoulli parameter a/d, the unnormalized binomial mass numerator is

\[
M_k={n\choose k}a^k(d-a)^{n-k},
\qquad \sum_k M_k=d^n.
\]

Rather than repeatedly exponentiating or reducing large fractions, it uses the exact integer recurrence

\[
M_{k+1}=M_k\frac{(n-k)a}{(k+1)(d-a)}.
\]

The denominator in this recurrence divides exactly. It constructs the null and alternative mass numerators on their common denominator d^n, finds the one randomized Neyman–Pearson boundary at alpha=1/20, and checks:
- exact attained null size;
- exact power >=4/5 at n;
- exact power <4/5 at n-1;
- the minimum n by monotone binary search over fixed-horizon optimal power.

This is an independent arithmetic implementation of the same finite Bernoulli testing authority, not a second general robust-test or minimax optimizer.

## Registered frontier

| epsilon upper bound | Worst null | Worst alternative | Minimum n |
|---:|---:|---:|---:|
| 0 | 1/4 | 3/4 | 6 |
| 1/20 | 3/10 | 7/10 | 10 |
| 1/12 | 1/3 | 2/3 | 14 |
| 3/20 | 2/5 | 3/5 | 39 |
| 1/5 | 9/20 | 11/20 | 154 |
| 9/40 | 19/40 | 21/40 | 619 |
| 6/25 | 49/100 | 51/100 | 3864 |

For interval-valued radius knowledge, this symmetric fixture uses the declared upper endpoint. At or above epsilon=1/4, the null and alternative families touch/overlap and the verifier returns unresolved rather than a sample size.

## Important separation of claims

- The original #14310 Rust implementation remains the small-n sequential-induction reference (including its existing 21/55/105 history checks).
- This new BigNat reference verifies fixed-horizon size/power/minimality at the larger n values only.
- The large-n frontier does not imply that the induced process, optional stopping, or sequential resource policy has been implemented at n=3,864.
- None of these synthetic Bernoulli results is a physical sensor or metrological qualification.

## Files

- scripts/research/sdcb_large_n_bernoulli_frontier.rs
- scripts/research/run_sdcb_large_n_bernoulli_frontier_tests.sh
- docs/research/SDCB_LARGE_N_BERNOULLI_FRONTIER_V1.json
- docs/research/SDCB_LARGE_N_BERNOULLI_FRONTIER_V1.md

Eight Rust tests are authored for BigNat operations, all seven exact frontier points, size/power/minimality, overlap/upper-radius behavior, and an explicit RADIUS_UNRESOLVED outcome when the upper radius is missing. OVERLAP and missing radius remain distinct dispositions. Compile/test and hosted CI remain pending.
