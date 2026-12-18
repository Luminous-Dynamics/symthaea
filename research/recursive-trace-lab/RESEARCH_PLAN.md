# Research plan: from trace kernels to recursive observers

## Research thesis

A system that can choose and revise the state-space representation through which it models a problem may adapt more effectively than a system restricted to a fixed representation. This is a testable hypothesis, not an assumed advantage of RTL.

The 2026 RTL proposal describes a hierarchy in which a current Markov process may continue within its current state space or step up to a policy that changes the state space; a meta-policy then governs policy selection, with possible further recursion. This lab will preserve that conceptual distinction and operationalize it incrementally.

## Proposed paradigm shifts (research hypotheses)

### 1. Representation is a controlled variable

Conventional agents often learn state features or select actions while their representational interface is fixed. Treat an observer window, abstraction, or model resolution as an explicit state variable that can be selected, evaluated, and changed. The key comparison is adaptive representation versus a fixed representation under matched information and compute budgets.

### 2. Dual-clock intelligence: visible dynamics and hidden cost

A trace chain compresses hidden excursions into visible transitions. Maintain two clocks:

- **visible time:** transitions observed by the selected window;
- **raw time:** underlying transitions and computation spent between visible returns.

Track expected return time, return-time variance/tails, hidden-state depth, memory, and solver cost. A coarser representation is not automatically more efficient if hidden excursions are expensive.

### 3. Exact semantics plus certified approximate abstraction

Keep exact finite-state trace as the semantic reference. Add approximate traces only as separate result types with explicit error bounds, assumptions, and calibration. Candidate methods include sparse solves, iterative solvers, low-rank methods, and sampled first-return estimates. Never silently replace an exact answer with an approximation.

### 4. Counterfactual frame selection

Evaluate several legal observer windows or abstractions against the same underlying trajectories and random seeds. Use common random numbers and paired comparisons to reduce noise. Compare prediction, task utility, robustness, and raw cost—not only a single entropy score.

### 5. Meta-policy as model criticism, not merely another selector

A meta-policy should be able to detect that its current policy catalogue is inadequate. It can propose a candidate frame or strategy after persistent prediction error, poor calibration, excessive regret, or distribution shift. Candidate promotion must pass held-out evaluation and safety constraints. A model must not certify its own new model solely by its own score.

### 6. Uncertainty decomposition

Separate aleatoric uncertainty (irreducible stochasticity) from epistemic uncertainty (uncertainty about the model). A meta-policy driven by total entropy alone may confuse noisy environments with ignorance. Study uncertainty-aware switching and calibration.

### 7. Causal frame changes

Future work should distinguish observational window changes from interventions. A frame that predicts well observationally may fail under intervention. Explore causal state partitions and counterfactual validation only after the first-return numerical core is stable.

### 8. Multi-agent observer ecology

Agents may hold different windows over a shared process. Study the costs and benefits of partial overlap, information exchange, disagreement, and negotiated resolution. Keep consensus separate from truth: shared selection of a frame does not prove that the frame is adequate.

## Formalization agenda

1. Define a typed set of state-space configurations and admissible restriction/expansion maps.
2. Define a policy kernel over those transformations, with explicit continue/step-up semantics.
3. Define meta-policy kernels over versioned policies and recurse over finite typed IDs rather than infinitely nested Rust values.
4. State conditions for existence of each trace (transience/return almost surely) and distinguish finite-state from countable-state cases.
5. Prove or mechanically check trace-tower composition and state-order conventions.
6. Specify the exact meaning of surprise and any policy-selection objective. Keep KL, Jensen–Shannon, Brier, total variation, expected free energy, task loss, switching cost, and computational cost as named alternatives rather than conflating them.
7. Define admissibility and safety constraints separately from optimization. A higher-level policy cannot grant itself authority.

## Applications, in order of testability

1. Synthetic switching-frame problems with known ground truth.
2. Partially observed navigation and multi-sensor tasks.
3. Symthaea attention and active-inference experiments, as a sidecar to existing FEP components.
4. Symtropy agents and multiscale simulation.
5. Sol-Atlas scale selection for geographic and infrastructure models.
6. Defensive cyber telemetry analysis, with strict separation between analysis and response authority.
7. Economic stress-testing and governance simulation.
8. Neuroscience and consciousness research as exploratory model-building only; the visualizer is not evidence of consciousness.
9. Fundamental physics conjectures only when the framework yields mathematically derived, falsifiable predictions. A simulation alone is not a physical derivation.

## Integration boundary

RTL Lab owns trace semantics, recursive model schemas, experiment definitions, and provenance. Symthaea FEP owns its established inference and action-selection components. Integration should occur through explicit adapters and baseline comparisons after the independent engine is validated.

For Mycelix/Platform, policy selection is not authority. Execution permissions, consent, identity, and enforcement must remain externally governed and independently checked.


## Updated frame semantics and closed-loop control agenda (2026-12-17)

The first implementation used “observer window” mainly for a subset (W\subseteq S). This is only one possible frame operation. Future formalization must distinguish:

- **return-window trace:** observe successive visits to a subset; time is compressed and duration must be retained;
- **state quotient:** map states to blocks; original time is preserved; exact quotient requires strong lumpability;
- **observation/sensor map:** change (O(o\mid s)) while latent dynamics continue;
- **policy-conditioned view:** preserve value/decisions only under a declared policy/goal/option;
- **external model frame:** requires explicit cross-model coupling.

The Rust prototype now has exact trace, first-hit handoff, joint return-time kernel, and exact strong-lumpability quotient primitives. It does not yet have approximate quotient certificates or a typed recursive registry.

Late-2026 hierarchical world-model work adds two mandatory constraints:
1. high-level predicted subgoals can differ from the actual low-level controller's landing distribution; learn and calibrate controller-conditioned handoff models;
2. frame planning must support backward reachability / goal-conditioned constraints, not only forward prediction and surprise-triggered switching.

The new research file `CLOSED_LOOP_FRAME_CONTROL.md` specifies these concepts and the corresponding benchmarks.
