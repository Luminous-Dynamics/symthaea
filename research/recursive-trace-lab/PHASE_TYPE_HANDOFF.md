# Compact phase-type representation for cross-frame handoffs

**Status: Rust reference implementation added 2026-12-17; compiler validation pending.**

## 1. State partition

Given a finite Markov chain P and ordered target frame V, partition
the remaining states into:
- R: states with a positive-probability path to V;
- U: states with no positive-probability path to V.

The transient block R is transient relative to the target. In a finite
chain, a closed recurrent class cannot lie wholly inside R because every
state in R has a path that leaves R toward V or U.

Define:

\[
Q=P_{RR},\qquad B=P_{RV},\qquad C=P_{RU}\mathbf{1}.
\]

For every base-state starting point s, define:
- A_s=P_sR;
- D_s=P_sV;
- u_s=P_sU.

The implementation stores Q, B, C, A, D, u, plus immediate t=0 mass for
starts already in V. It also stores the eventual destination and non-arrival
laws from the checked first-hit solve.

## 2. Complete destination/time law

For s outside V, the exact first-hit probability at raw transition count t is:

\[
J_s(1)=D_s,
\qquad
J_s(t)=A_sQ^{t-2}B,\quad t\geq 2.
\]

For s in V, the first hit is immediate at t=0. The API uses the caller's
target order for every destination column.

The first-hit eventual destination distribution is:

\[
H_s=D_s+A_s(I-Q)^{-1}B.
\]

The eventual non-arrival probability is:

\[
N_s=u_s+A_s(I-Q)^{-1}C.
\]

Therefore, for every base start state:

\[
\sum_{t=0}^{\infty}J_s(t)\mathbf{1}+N_s=1,
\]

with the t=0 point mass used for starts in the target. N_s includes both
immediate entry into U and paths that enter R before later exiting to U.
The explicit C vector is the per-transient-state one-step absorption mass
into U.

## 3. Rust API

MarkovKernel::first_hit_phase_type(target) constructs FirstHitPhaseType:

- transient_states;
- transient_kernel (Q);
- absorption_kernel (B);
- non_arrival_absorption_probabilities (C);
- initial_transient_probabilities (A);
- one_step_target_probabilities (D);
- immediate_non_arrival_probability (u);
- t=0 mass for states already in the target;
- checked eventual destination/non-arrival probabilities.

destination_probabilities_at(t) computes one destination/time slice.
destination_probabilities_through_horizon(H) evaluates t=0..H in one
forward recurrence. first_hit_time_distribution now uses this phase-type
recurrence, then computes right-censored late-arrival mass by destination as
the eventual probability minus the observed mass. The never-arrival bucket
stays separate.

This representation avoids materializing an infinite PMF. It also makes
duration-tail analysis and future matrix-exponential/phase-type algorithms
possible without pretending the late tail is a single scalar.

## 4. Validation

Rust tests compare the phase-type representation against the finite-horizon
first-hit API, test target ordering, and check row decomposition:

\[
Q\mathbf{1}+B\mathbf{1}+C=\mathbf{1}.
\]

The existing exact-rational first-hit-time oracle independently enumerates
finite first-hit PMFs and checks eventual mass, late-by-destination mass, and
never-arrival mass. A new exact-rational phase-type oracle checks the
factorization A Q^(t-2) B, eventual absorption into target or U, and
consistency with explicit path enumeration. It does not compile the Rust
implementation.

## 5. Limits

The phase-type form is exact relative to the supplied finite discrete Markov
model. It is not automatically valid for non-Markov latent states, unknown
cross-model couplings, or a controller with omitted history. Such systems
must augment state with sufficient controller/context memory or provide an
explicit coupling model.

Numerical evaluation of (I-Q)^(-1) inherits the reference solver's
conditioning limitations. This API is not yet an interval-certified,
arbitrary-precision, or sparse phase-type solver.
