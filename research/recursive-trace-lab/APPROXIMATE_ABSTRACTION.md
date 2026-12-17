# Approximate state aggregation with an explicit path-law certificate

**Status: research implementation added 2026-12-17; Rust compilation is awaiting CI.** This module is distinct from exact strong lumpability. Exact quotienting remains strict and continues to reject non-lumpable partitions.

## 1. Definition

Let P be a finite Markov kernel on S, and let phi:S -> {1,...,m} be a
total partition map with blocks C_1,...,C_m. For a concrete state x, define
its one-step abstract transition distribution

q_x(j) = sum_{z in C_j} P(x,z).

For each source block C_i, define the quotient row as the uniform barycentre

P_bar(i,j) = (1 / |C_i|) sum_{x in C_i} q_x(j).

The within-block one-step defect is

epsilon_TV = max_i max_{x,y in C_i} (1/2) sum_j |q_x(j)-q_y(j)|.

This is not an exact Markov quotient unless the defect is zero. The
barycentre is a declared approximation, not an arbitrary representative row.

## 2. Finite-horizon theorem

Let Y_t = phi(X_t) be the abstracted process, and let Y_bar_t be the
Markov chain with kernel P_bar. Start both from the same abstract block;
the original chain may start from any concrete state or distribution inside
that block. Then for every H >= 0,

TV( Law(Y_0:H), Law(Y_bar_0:H) ) <= min(1, H * epsilon_TV).

**Proof sketch.** For every x in C_i, convexity of total variation gives

TV(q_x, P_bar(i,.))
= TV(q_x, (1/|C_i|) sum_{y in C_i} q_y)
<= (1/|C_i|) sum_{y in C_i} TV(q_x,q_y)
<= epsilon_TV.

Conditioned on any observed abstract history ending in block C_i, the
next abstract-state distribution in the original process is a mixture of
the q_x for x in C_i. That mixture is also within epsilon_TV of the
quotient row by convexity. Couple each next abstract transition using a
maximal coupling. Conditional on the coupled histories still agreeing, the
next-step disagreement probability is at most epsilon_TV. A union bound
over H transitions gives H*epsilon_TV; TV is also at most one.

For any event or bounded [0,1]-valued score defined on the abstract block
trajectory, the difference in its expectation is bounded by the same
path-law TV bound.

## 3. What the certificate does and does not mean

It certifies finite-horizon abstract trajectory distributions. It does
not, by itself, certify hidden-state trajectories, reward preservation,
optimal-policy preservation, discounted value error, continuous-state
approximation, or a controller's ability to execute an abstract transition.
Those require additional reward, action, policy, metric, and/or coupling
assumptions and separate certificates.

For an MDP, compute a defect for each action and take the maximum over
the action set only when action labels and availability are shared across
states in each block. If the policy depends on hidden distinctions inside a
block, either prove a policy-specific contract or augment the abstract state
with the information used by that policy. Do not silently assume policy
invariance.

The bound is sufficient and may be conservative. It grows linearly with
horizon until it saturates at one. Tighter transient-distribution and
aggregation bounds are an active research area; this simple coupling
certificate is a transparent baseline, not a claim to supersede that work.

## 4. API and semantic separation

src/approximate.rs adds MarkovKernel::approximate_quotient and returns:
- a quotient kernel formed by uniform barycentres;
- the original-state-to-block map;
- the maximum pairwise within-block one-step TV defect;
- horizon_tv_bound(H) = min(1, H * defect).

MarkovKernel::quotient remains the exact operation. Its non-lumpability
error is not weakened. Callers must inspect the approximate certificate and
choose an admissible horizon/error budget explicitly.

## 5. Validation

The Rust module adds tests for:
- exact partitions yielding zero defect;
- a non-lumpable three-state partition with defect 0.1 and a 3-step bound of 0.3;
- malformed partition rejection.

An independent Python path enumerator checked 10,000 seeded random finite
kernels, every initial state, and horizons 1 through 4. No enumerated
abstract path-law TV distance exceeded min(1, H * epsilon). This is
independent mathematical-fixture validation, not Rust compilation or proof
of correctness of the Rust implementation. The property-oracle script and
seed are part of the reproducibility record.

## 6. Related work and novelty boundary

Formal Markov-chain state-reduction bounds already exist, including work that
bounds transient-distribution approximation error and studies lumpability
as a special case. Approximate probabilistic bisimulation also has established
theory. RTL must not claim novelty for approximate aggregation or TV bounds
in isolation.

The RTL research question is whether this certificate can be composed with
typed return-time traces, first-hit handoffs, controller-conditioned landing
kernels, and a decision layer that spends an explicit error budget across
multiple frame transformations. Any composed guarantee must account for
the metrics and horizons of every operator; simply adding certificates
without a valid composition theorem is not acceptable.

References:
- Michel & Siegle, “Formal error bounds for the state space reduction of
  Markov chains,” Performance Evaluation 167 (2025), 102464,
  DOI: 10.1016/j.peva.2024.102464.
- “Approximate Probabilistic Bisimulation for Continuous-Time Markov Chains,”
  CAV 2025.
