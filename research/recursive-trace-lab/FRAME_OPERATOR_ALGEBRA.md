# A typed algebra of observer-frame operators

**Status: architecture proposal, 2026-12-17.** The finite-state trace, quotient,
policy and handoff primitives are implemented in the research crate. The
typed compiler and proof-carrying frame registry described here are not yet
implemented.

## 1. The architectural shift

Do not model an observer frame as an arbitrary mask, hierarchy level, or
latent vector. A frame is a typed view of a declared dynamical process, and
changing frames is an operation with preconditions, clock semantics,
preserved quantities, and explicit failure modes.

The central abstraction becomes a **frame operator**:

\[
\mathcal{T}: \mathsf{Frame}(A)\longrightarrow\mathsf{Frame}(B)
\]

with a contract that states:
- source and target state identities;
- source model and controller versions;
- mathematical operator and required assumptions;
- whether the state space, observation map, policy, or clock changes;
- preserved law and discarded information;
- error metric and finite-horizon/error budget, if approximate;
- time, censoring, and non-arrival semantics;
- compute/memory estimate and reproducibility receipt.

A meta-policy chooses only among valid operators. It does not get to redefine
their semantics while optimizing reward or prediction.

## 2. Operators are not interchangeable

### 2.1 First-return trace

\[
\mathsf{Trace}_W:
\mathsf{Markov}(S,\text{raw clock})
\to
\mathsf{MarkovRenewal}(W,\text{raw duration}).
\]

Precondition: the reachable hidden block is transient. The first-return state
law is exact. Its reduced transition index counts visible returns, not raw
steps. If duration is omitted, the clock semantics have changed and the output
is not an exact representation of raw-time behavior. Keep the joint
destination/duration law and its tail.

### 2.2 State quotient

\[
\mathsf{Quotient}_\phi:
\mathsf{Markov}(S,t)
\to
\mathsf{Markov}(\phi(S),t).
\]

Precondition for zero-error quotient: strong lumpability. For an approximate
barycentric quotient, attach the finite-horizon block-path TV certificate.
The state identity changes; the raw time index does not.

### 2.3 Observation or sensor model

\[
\mathsf{Observe}_O:
\mathsf{LatentProcess}(S)
\to
\mathsf{BeliefProcess}(\Delta(S),O).
\]

The latent chain continues to evolve. Observations are emissions from the
latent state. An observation map is not a Markov quotient unless a separate
lumpability or predictive-sufficiency condition is established. Sensor
subsampling also changes the observation clock.

### 2.4 Policy-conditioned dynamics

\[
\mathsf{CloseLoop}_\pi:
\mathsf{ActionModel}(S,A)
\to
\mathsf{Markov}(S,\text{controller }\pi).
\]

For a stationary state-conditioned policy,
\(P^\pi(s,s')=\sum_a\pi(a\mid s)P_a(s,s')\). A history-dependent policy must
carry sufficient controller memory in the state. A belief-conditioned
controller is not silently promoted to a state-conditioned table.

### 2.5 First-hit handoff

\[
\mathsf{Handoff}_V:
\mathsf{Markov}(S,\text{raw clock})
\to
\mathsf{FirstHit}(V\times\mathbb{N}_0\cup\{\bot\}).
\]

The law preserves target identity, elapsed raw transitions, late-arrival
mass, and never-arrival mass. A finite horizon creates a right-censored
late bucket; exact tail-time operations require a phase-type or other
validated tail representation.

### 2.6 External model coupling

A frame from a different simulator, world model, physical subsystem, or
agent has no implied state correspondence. It requires an explicit transport
or coupling kernel, provenance, and a validation domain. A matching label
does not imply matching state identity.

## 3. Typing and effect contract

A frame contract should minimally bind:

| Field | Meaning |
|---|---|
| frame_id / schema_id | Stable identity and typed state schema |
| base_model_digest | Exact transition model provenance |
| controller_digest | Deployed controller version when applicable |
| operator_kind | trace, quotient, observation, policy, handoff, external coupling |
| source / target schema | Input and output types with explicit state mapping |
| clock_effect | raw, visible-return, sampled-observation, event, or censored |
| assumptions | transience, lumpability, stationary policy, coupling validity |
| preservation | transition, reward, observation, duration, or stated subset |
| approximation | metric, epsilon, horizon, confidence, and composition domain |
| failure semantics | reject, non-arrival, unknown, or explicit uncertainty |
| resource receipt | runtime, memory, and solver diagnostics |
| provenance | source hash, seed, fixture, toolchain, and validation digest |

Unknown fields that are needed to establish a precondition are not defaults.
They block the transformation. This follows the lab's fail-closed boundary:
unknown semantics do not authorize state mutation or frame switching.

## 4. Composition rules

Two operators compose only if the output contract of the first satisfies the
input contract of the second. The compiler checks:
1. schema/state-map compatibility;
2. clock compatibility (or an explicit clock-transport operator);
3. controller-version compatibility;
4. proof preconditions and their domains;
5. error metric compatibility;
6. preservation of non-arrival and censoring states;
7. accumulated resource and error budgets.

For a sequence of typed stochastic kernels with uniform same-space row TV
errors epsilon_i, the composed output-law bound is at most
min(1, sum epsilon_i). This does not let us add arbitrary metrics: a
block-path TV error, a control-value error, a sensor reconstruction loss,
and a physical model discrepancy are different contracts until a bridge
theorem relates them.

Exact first-return tracing has zero mathematical approximation error when
its assumptions hold, but dropping the raw-duration component is still an
information loss. Exact lumpability preserves the quotient chain at the same
time index. Approximate lumpability has a finite-horizon path-law bound.
Observation models preserve latent dynamics but change what the agent sees.
The type system must keep these statements separate.

## 5. The verified frame compiler

The long-term system can be a small compiler pipeline:

1. **Declare:** describe source process, state identities, controller, and
   candidate frames.
2. **Type-check:** reject incompatible state and clock transitions.
3. **Prove:** run exact checks or load a reproducible certificate for
   transience, lumpability, or approximation.
4. **Cost:** estimate solver/transform cost and runtime duration.
5. **Compile:** produce immutable frame operator with versioned proof receipt.
6. **Select:** allow the meta-policy to compare only compiled legal choices.
7. **Execute:** apply the transform under the declared controller and
   authorization boundary.
8. **Observe:** measure real landing/handoff outcomes and attribute mismatch.
9. **Reconcile:** update model and certificate; invalidate stale receipts when
   source or controller digests change.

The compiler does not establish truth merely because a certificate exists:
certificates are always relative to their model, data, assumptions, and
version. Independent measurement and provenance remain separate.

## 6. Competitive value and falsification

This architecture is not novel merely because it names several abstraction
types. Its value must show up in a better measured decision frontier than
Q-Shaped Options, stable temporal abstraction, policy-wise free-energy
abstraction, H-JEPA/FoBA world models, and LAPA-style controller-in-loop
adaptation.

The strongest falsifiable claim is:

> Under a matched task, model, controller, telemetry, practice budget, and
> compute budget, typed frame operators with time-resolved handoffs and
> composable error certificates enable better held-out task performance or
> calibration at equal-or-lower raw compute, without increasing non-arrival
> failures or frame-switch churn.

Primary ablations:
- typed operators vs one generic latent abstraction;
- exact trace only vs trace plus duration law;
- destination-only handoff vs destination/time/non-arrival handoff;
- mean landing vs calibrated distribution/phase-type law;
- forward uncertainty vs forward plus backward reachability;
- no certificate budget vs composed per-edge budget;
- unrestricted switching vs compiler-checked legal transformations.

Ablate these independently. If the type system adds auditability but no
decision benefit, report that as an engineering result, not an algorithmic
SOTA win.
