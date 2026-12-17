# Recursive observer model schema (proposal)

**Status: design proposal, not yet an established RTL theorem.** The schema below makes the 2026 policy/meta-policy proposal executable without confusing mathematical trace operations with decision objectives or permissions.

## 1. Three different state spaces

Keep these separate:

1. **Experience state space** `S`: states of the underlying finite process.
2. **Observer-frame space** `F`: legal windows/configurations over `S`.
3. **Policy space** `Π`: policies that select among observer frames and define when to continue or step up.

A meta-policy acts over `Π`. Further recursion acts over the strategy objects at the previous level. These levels must not be encoded as if they were all the same kind of state.

## 2. Typed model objects

Proposed IDs:

- `ProcessId`
- `StateId`
- `FrameId`
- `PolicyId`
- `MetaPolicyId`
- `ModelVersion`

A `ProcessModel` stores the base kernel and its state IDs. A `FrameConfig` stores the process version, an ordered observer window, and its declared semantics (restriction, expansion, projection, or feature abstraction). A `PolicyModel` stores the decision rule and transition kernel over frame configurations. A `MetaPolicyModel` stores the transition kernel over policy versions.

The Rust implementation should use a versioned registry keyed by typed IDs, not an infinitely nested recursive Rust struct. Every reference must resolve to a model version and content digest.

## 3. Continue versus step-up

The policy-level controller must represent two different events explicitly:

- **Continue:** take the next transition in the current observer-relative process.
- **Step up:** select a different legal observer frame and perform a defined handoff into that frame.

A frame-switch action is not fully specified by selecting a new frame ID. The model must specify how the current state/belief is transported, what happens when the windows do not overlap, whether the handoff almost surely terminates, and how much raw time it consumes.

## 4. Cross-frame handoff is a first-class kernel

This is a key open design problem and should not be hidden inside the UI.

Suppose the agent currently observes `W` and the next frame is `V`. If the current visible state is not in `V`, a naïve switch cannot simply rename the state. Possible semantics include:

1. **Shared latent-state semantics:** retain a belief over the base process state and project it into the new frame. This is the cleanest semantics when a trusted common base process exists.
2. **First-hit handoff:** starting from the current base state, evolve the raw chain until the next hit of `V`; record the target-state distribution and raw duration. Handle non-arrival explicitly.
3. **Explicit coupling semantics:** where frames come from different models or incompatible abstractions, require a declared stochastic coupling/transport kernel. Do not invent a mapping.

A future `FrameHandoff` should return both a target-state/belief distribution and duration/cost diagnostics. This creates a Markov-renewal or semi-Markov layer when handoff durations vary. It also prevents recursive policy switching from erasing the hidden cost of changing viewpoint.

## 5. Markov property and memory

A policy that depends on recent prediction errors, history, or latent uncertainty is not generally a memoryless Markov kernel over `FrameId` alone. Either:

- augment the state with a sufficient statistic (belief, context ID, recent error summary, or controller state); or
- explicitly define a history-dependent policy and state the approximation used.

Do not label a history-dependent process Markov without augmenting its state.

## 6. Candidate kernel signatures

The following are conceptual signatures, not yet production Rust types:

\[
P_f : S_f \to \Delta(S_f)
\]

\[
K_\pi : C \times F \to \Delta(\text{Continue} \cup \text{Switch}(F))
\]

\[
H_{f\to g}: S_f \to \Delta(S_g \times D)
\]

\[
M_\mu : C' \times \Pi \to \Delta(\Pi)
\]

Here `C`/`C'` are explicit controller contexts and `D` is a duration/cost record. A higher-order policy may itself be selected by a meta-meta-policy. Each level needs its own well-formedness conditions and termination/return assumptions.

## 7. Objective separation

A selector may combine several scores, but do not collapse them prematurely:

- predictive score / surprise (with an explicitly chosen proper scoring rule or divergence);
- task utility / regret;
- epistemic uncertainty;
- switching cost and raw transition duration;
- numerical/model uncertainty;
- safety and admissibility constraints.

A weighted objective is an engineering choice. Publish the terms, units, calibration, and sensitivity analysis. Hard authority constraints must not be represented as soft rewards.

## 8. Invariants

- Every referenced process, frame, and policy version exists.
- Every frame is legal under its declared base-process semantics.
- Every trace is defined under stated return/transience assumptions.
- Every frame switch uses an explicit handoff or a retained shared latent belief.
- Every variable-duration transition records duration/cost.
- Model and policy updates are versioned and replayable.
- The policy hierarchy cannot grant itself execution authority.
