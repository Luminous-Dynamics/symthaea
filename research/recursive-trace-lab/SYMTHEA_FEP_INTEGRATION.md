# Symthaea FEP integration boundary

**Status: integration design; no production FEP code is changed in this branch.**

A source inspection of the current Symthaea main branch shows that the existing FEP implementation already has action-conditioned transition models, continuous belief means, discrete mode probabilities, expected-free-energy components, and a two-agent hierarchical manager. RTL should complement these structures rather than duplicate them.

## Relevant existing interfaces

- `symthaea_fep::ActiveInferenceAgent` exposes its configuration, belief, generative model, expected-free-energy computer, and related components.
- `GenerativeModel.transition_matrices` is action-indexed: each matrix represents (P(s'\mid s,a)). The prediction code indexes rows by current state and columns by next state.
- `HiddenState.mean` is a continuous state estimate, not automatically a categorical probability distribution.
- `HiddenState.mode_probs` is the discrete mode distribution, but its length is not guaranteed to equal the transition-model state dimension.
- `ExpectedFreeEnergyResult` exposes total, pragmatic, epistemic, and novelty terms for a candidate action.
- `HierarchicalFepManager` coordinates a cortex and motor `ActiveInferenceAgent` using top-down priors. That is a useful hierarchical-control baseline, but it is not itself an RTL policy/meta-policy hierarchy.

These details imply that no direct cast from `HiddenState` to a Markov distribution is safe without a declared state mapping and normalization checks.

## Adapter proposal

Create an optional experimental adapter outside production FEP:

`rtl-fep-adapter` (future crate, not yet implemented).

Its responsibilities:

1. Accept a declared discrete base-state mapping for the FEP generative model.
2. Validate each action-conditioned transition matrix as a finite row-stochastic kernel before constructing an RTL kernel.
3. Preserve action identity: compute or cache trace/handoff results per action, rather than averaging action models without a justified policy distribution.
4. Accept an explicit normalized belief over base states. Do not infer it from continuous means.
5. Evaluate candidate observer frames with the RTL controller while leaving FEP's action selection and expected-free-energy calculation unchanged in the first integration.
6. Return a new observation/frame selection plus handoff mass, conditional duration, and provenance. The caller decides whether/how the FEP observation model is reconfigured.
7. Keep policy adaptation separate from authority to execute real-world actions.

## First integration experiment

Use a small tabular FEP fixture with:

- 8–32 discrete base states;
- 2–4 action-conditioned row-stochastic transition matrices;
- two or more legal observer frames;
- a declared mapping from `mode_probs` to the base state space (or a separate categorical belief object);
- known regime changes and observation noise.

Compare:

- existing FEP with a fixed observation frame;
- existing FEP plus an RTL policy-level frame selector;
- existing FEP plus RTL meta-policy over frame-selection policies;
- oracle frame selector;
- random frame switching;
- FEP's current hierarchical manager as a distinct baseline.

Primary outcomes: held-out predictive log loss, task reward, cumulative regret, recovery after regime shifts, frame-switch frequency, handoff failure mass, raw handoff duration, wall-clock and memory overhead.

## Integration gates

- No changes to production FEP until adapter semantics are reviewed.
- Every action model passes kernel validation.
- Belief/frame transport preserves probability mass and exposes non-arrival.
- Baseline FEP behavior is unchanged when RTL is disabled.
- RTL-enabled behavior is deterministically replayable from model digest and seed.
- Performance and task comparisons use paired seeds and identical information/compute budgets.
- Consciousness indicators or Φ values are not treated as proof that the integrated agent is conscious.
