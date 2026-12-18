# Composing frame handoffs with explicit error budgets

**Status: theorem-level design note, 2026-12-17.** This is a contract proposal, not a claim that the current finite-horizon API already implements arbitrary temporal composition.

## 1. Outcome space

For a handoff from frame i to frame i+1, the complete semi-Markov outcome is

\[
\Omega_i = (V_{i+1}\times\mathbb{N}_0)\cup\{\bot\},
\]

where an outcome (v,t) means the first target-frame state is v after t raw
transitions, and \(\bot\) means the target frame is never reached. A source
already in the target frame has t=0. Every row of the handoff kernel
\(K_i(x,\cdot)\) is normalized over all finite arrival times and \(\bot\).

The current first_hit_time_distribution API provides a finite-horizon
censored view:
- explicit destination/time mass for 0 through H;
- late-arrival mass after H, with destination retained;
- never-arrival mass.

It does **not** resolve exact durations within the late-arrival bucket.
Consequently it supports destination and mass accounting, but not exact
cumulative-duration composition, duration quantiles beyond H, or
time-dependent downstream control when the previous arrival is censored.

## 2. Sequential-kernel composition theorem

Suppose frame handoff i is represented by a Markov kernel
\(K_i:E_{i-1}\to\mathcal{P}(E_i)\), and its approximation by
\(\widehat K_i\) has a uniform total-variation certificate

\[
\sup_{x\in E_{i-1}}
\|K_i(x,\cdot)-\widehat K_i(x,\cdot)\|_{\mathrm{TV}}
\leq\epsilon_i.
\]

All kernels in a composition must share the same typed input/output
spaces, state identity map, and absorbing semantics for non-arrival. Then,
for any initial distribution \(\mu\),

\[
\left\|\mu K_1K_2\cdots K_L -
\mu\widehat K_1\widehat K_2\cdots\widehat K_L\right\|_{\mathrm{TV}}
\leq \min\left(1,\sum_{i=1}^{L}\epsilon_i\right).
\]

**Proof sketch.** Telescope the difference of products by replacing one
kernel at a time. Each term has one factor \(K_i-\widehat K_i\); applying
stochastic kernels before or after a signed measure cannot increase its
total-variation norm. The uniform row bound controls the term by
\(\epsilon_i\). Sum the terms and use that TV is at most one.

For temporal handoffs, outcomes should retain (destination, duration) and
the composition map adds durations. Addition is a measurable push-forward,
so it cannot increase TV. A never-arrival outcome is absorbing: once it
occurs, later frame handoffs are not executed. If a later policy depends on
absolute time, the time/clock state must be included in the kernel input.

## 3. What may be composed

The theorem applies only when each epsilon measures the same outcome space
and each approximate kernel is uniformly bounded for every input state
admitted by the next transform. It does not permit adding an approximate
quotient's block-path epsilon to an unrelated handoff epsilon without first
proving that the quotient abstraction and the handoff kernel share a
compatible state map and metric.

In particular:
- A one-step approximate quotient certificate bounds abstract block paths
  for H base transitions. It is not automatically a bound on a first-hit
  distribution or its duration law.
- A finite-horizon right-censored handoff law can be composed only under
  explicitly censored time semantics (e.g. durations are saturated at
  "greater than H") and only when downstream behavior does not depend on the missing
  exact tail duration.
- If quantiles, deadlines, discounting, or time-varying controllers matter,
  retain a full duration law or a phase-type representation rather than
  hiding the tail in a single expected value.

## 4. Candidate exact representation: phase-type handoff

For a finite base chain, let R be the non-target states that can reach the
target, U the non-target states that cannot, and V the ordered target set.
Let
- Q=P_RR;
- B=P_RV;
- A_s=P_sR for a source state s outside V;
- D_s=P_sV for direct first-step arrivals;
- u_s=P_sU for immediate transitions to a non-arrival class.

For a source s outside V, the destination/time mass is:
- at t=1: D_s;
- at t>=2: A_s Q^(t-2) B.

Let c be the vector with c[r] = sum over u in U of P(r,u). The eventual
non-arrival probability from source s is
u_s + A_s (I-Q)^(-1) c, where u_s is the one-step mass from s into U.
This includes paths that enter R first and later fall into U; it is not just
the immediate mass u_s. Since Q is transient on R, this is a finite
phase-type representation of the complete first-hit time/destination law. Source states already in V have an immediate
t=0 point mass. This representation avoids materializing an infinite PMF and
supports matrix-power evaluation, tail bounds, and exact duration composition.

The Rust reference now exposes a compact FirstHitPhaseType with Q, B, C, A,
D, and u components, plus a one-pass finite-horizon evaluator. The exact
Fraction oracle checks its A Q^(t-2) B factorization and eventual non-arrival
mass on 2,500 random kernels. However, full semi-Markov composition with exact
duration remains a separate next step: the current finite-horizon API still
compresses arrivals after H into a destination-resolved right-censored bucket.
Only complete (or rigorously bounded) duration outcomes may be used for exact
cumulative-time composition.

## 5. Benchmark implications

For each edge and the composed plan, report:
- destination/time negative log likelihood or another proper discrete
  distribution score;
- Brier score for arrival, destination, and deadline success;
- calibration of eventual arrival and horizon exceedance;
- non-arrival false-negative rate (never-arrival must never be relabeled as
  late arrival);
- elapsed-time quantile error and deadline success;
- empirical TV or a justified upper bound for finite outcome alphabets;
- composed TV certificate versus observed end-to-end discrepancy;
- raw compute, memory, and frame-switch count.

Use a matched LAPA-style mean-landing baseline, a calibrated landing
distribution baseline, a phase-type/Markov renewal baseline, and the
controller-conditioned full-state model. Match controller, practice
episodes, telemetry, training data, and inference budgets.
