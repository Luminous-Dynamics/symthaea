# First-hit handoff semantics

**Status: implemented prototype semantics; the recursive-agent interpretation remains a proposal.**

A frame change must specify how the current state or belief is represented in the target frame. When frames are subsets of one trusted base Markov chain, the first-hit construction provides a precise, auditable handoff.

## 1. Setup

Let the base process have a finite row-stochastic kernel (P) over (S), and let (V\subseteq S) be the ordered target frame. Partition the non-target states into:

- (R): states outside (V) from which at least one state in (V) is reachable along positive-probability edges;
- (U): states outside (V) from which no state in (V) is reachable.

Write (Q=P_{RR}) and (B=P_{RV}).

Because the state space is finite and every state in (R) has a positive-probability path to (V), (Q) has no closed recurrent class wholly contained in (R). Therefore (Q) is transient in exact arithmetic and the fundamental matrix exists:

\[
N=(I-Q)^{-1}.
\]

## 2. First-hit distribution

Define (H_{ij}) as the probability that, starting from state (i\in R), the first state reached in the target frame is target state (j\in V).

First-step decomposition gives:

\[
H=QH+B
\]

and hence:

\[
\boxed{H=(I-Q)^{-1}B.}
\]

The implementation solves ((I-Q)H=B) without constructing an explicit inverse.

Rows for start states already in (V) are the identity (the handoff is immediate). Rows for states in (U) are all zero.

The total arrival probability is (h_i=\sum_{j\in V}H_{ij}). The non-arrival probability is (1-h_i). Thus rows may be substochastic. **Do not renormalize them:** lost probability mass is a real possibility that the target frame is never reached.

## 3. Conditional handoff duration

Let (T) be the number of raw transitions until the first hit of (V). Define:

\[
g_i=\mathbb{E}_i[T\,\mathbf{1}_{\{T<\infty\}}].
\]

For (i\in R), first-step decomposition gives:

\[
g=Qg+h
\]

so:

\[
\boxed{(I-Q)g=h.}
\]

The expected number of raw transitions conditional on eventual arrival is:

\[
\mathbb{E}_i[T\mid T<\infty]=g_i/h_i,
\]

provided (h_i>0). For (h_i=0), conditional duration is undefined and returned as `None`. A start already in (V) has duration zero.

The implementation returns:
- target-state first-hit probabilities for every base start state;
- total hit probability;
- non-arrival probability;
- conditional expected raw duration given arrival;
- linear residual and minimum absolute pivot diagnostics.

The pivot is only a numerical warning metric, not a condition-number estimate.

## 4. Handoffs from beliefs

If the current observer only knows a belief (b) over base states, not the exact state, the target-state distribution is:

\[
p_V=b^\top H.
\]

The total handoff success probability is (b^\top H\mathbf{1}). The conditional expected duration can be obtained by applying the same belief to (g) and dividing by the success probability.

This makes explicit an important requirement: if a policy's choice depends on history or a belief, that belief/context must be part of the controller state for the augmented system to be Markov.

## 5. Limits and next work

- This construction assumes both frames refer to the same declared base process.
- It does not invent mappings between unrelated models. Cross-model transitions require an explicit coupling/transport kernel.
- Positive-edge reachability is exact at the supplied floating-point input level. Very small probabilities and ill-conditioned ((I-Q)) systems require better conditioning diagnostics and potentially interval/error bounds.
- The full finite-horizon first-hit destination/time law is now available with late-arrival mass by destination and separate never-arrival mass; see Section 6. The late bucket is right-censored and does not encode the conditional distribution of times beyond the horizon.
- If a frame switch is intended to be an instantaneous change of representation rather than physical evolution until first hit, use shared latent-state belief projection instead. Do not conflate those two semantics.


## 6. Time-resolved handoff law

The Rust reference now exposes
`first_hit_time_distribution(target, horizon)`. It retains:
- `joint_probabilities[i][t][j]`: first arrival at target state j at raw
  transition count t, including t=0 when the start is already in the target;
- `tail_target_probabilities[i][j]`: eventual arrival at j strictly after
  the explicit horizon (right-censored duration, destination retained);
- `non_arrival_probability[i]`: probability the target is never reached;
- `tail_probability[i]`: total late-arrival mass;
- conditional expected duration given eventual arrival;
- maximum per-start mass-balance error.

For each start state i, the identity is

```text
sum(t=0..H, j) J[i,t,j]
+ sum(j) L[i,j](H)
+ N[i]
= 1
```

where J is the explicit destination/time law, L is late-arrival mass by
destination, and N is never-arrival mass. The API derives L from the eventual
first-hit destination law minus the observed finite-horizon mass; it does not
renormalize missing probability.

The late-arrival bucket retains which target is eventually reached but does
not retain the full conditional duration distribution beyond H. A larger
horizon, a phase-type representation, or a tail bound is required for
quantiles and risk-sensitive duration decisions.

Added Rust tests cover:
- a geometric first-hit law with hit-at-times 1, 2, and 3, plus late arrival
  and a never-arrival trap;
- starts already in the target (t=0);
- target-order preservation;
- zero explicit horizon, where all eventual arrivals are in the
  destination-resolved late bucket.

An exact-rational Python oracle checks 2,000 seeded finite kernels, all start
states and target ordering, and horizons 0, 1, 2, 5, and 8. The oracle
separately solves eventual first-hit probabilities and enumerates the
finite-horizon time law. Seed: 0xF17A17. This is mathematical-fixture
validation, not Rust compilation; the new Rust tests remain subject to CI.
