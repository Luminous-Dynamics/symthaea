# Recursive Trace Lab visualizer specification

**Status: product/engineering specification.** The visualizer is a research instrument. Numerical results must come from the Rust engine, not from browser-side reimplementations.

## Primary workspace

A single workspace with four synchronized views:

### 1. Process view

- Display the full finite state graph, directed edges, and transition probabilities.
- Distinguish visible states from hidden states with explicit legend and accessible labels.
- Selecting a state reveals its transition row and path/return statistics.
- Allow sorting, filtering, and layout changes without changing the model.

### 2. Observer-frame view

- Display the currently selected frame and its semantic type: return window, exact/approximate partition, or observation model.
- Display the currently selected window and candidate restrictions/expansions.
- Keep subset trace and partition quotient in separate panels; never silently compare them as the same operation.
- For partitions, expose block memberships, strong-lumpability residuals, and any approximate abstraction certificate.
- Show the raw process beside the traced first-return kernel.
- Highlight each hidden excursion contribution to an effective edge.
- Expose the matrix equation and solve diagnostics: residual, row-sum error, pivot/conditioning warning, and expected raw return steps.
- Show the joint first-return kernel K(i,j,t): destination state conditioned on return duration.
- Plot finite-horizon duration PMFs, survival/tail curves, and destination-conditioned waiting-time distributions; distinguish the exact computed horizon from the remaining tail mass.
- Support exact rational display when fixtures are rational, plus floating-point precision controls.

### 3. Recursive hierarchy view

- Level 0: experience/process kernel.
- Level 1: frame and continue/step-up policy.
- Level 2: meta-policy over policies.
- Higher levels: optional, finite, user-controlled depth.
- Clicking any node reveals its state space, kernel, version, source digest, and incoming/outgoing transitions.
- Do not merge distinct object types merely to simplify a graph visualization.

### 4. Temporal playback

- Play, pause, single-step, rewind, and deterministic replay.
- Show raw transitions and visible returns on separate synchronized timelines.
- Show frame-switch events and their handoff durations/costs.
- Allow side-by-side counterfactual runs with common random seeds.
- Mark unavailable/undefined traces and non-returning hidden classes explicitly.

## Research panels

- **Probability:** transition matrix, stationary distribution when well-defined, entropy/rates, joint destination-duration kernel, return-time PMF, hazard/survival curves, and tail mass.
- **Abstraction:** partition membership, strong-lumpability checks, state-aggregation error certificates, and the distinction between a quotient and a return trace.
- **Numerical health:** row sums, residual, pivot/condition estimate, floating-point precision, solver/backend.
- **Policy rationale:** available alternatives, objective components, uncertainty decomposition, switching penalty, constraint rejections.
- **Provenance:** model version, input digest, engine version, seed, fixture, and exact source/evidence links.
- **Comparison:** fixed frame, adaptive frame, lumpability baseline, options/SMDP, POMDP/active-inference baseline, and ablations.

## Interaction contract

The UI may change display settings, select an observer window, request a trace, and control playback. It must not directly edit computed transition probabilities. Model mutations are explicit commands that create a new version and an audit record.

A trace result should be immutable and carry the input digest, selected indices/IDs, solver metadata, output kernel, and diagnostics. Any visual element displaying a number should be traceable to that result object.

## Rust-first implementation direction

- Keep `rtl-math` pure Rust and UI-independent.
- Add a `rtl-model` schema crate only after `RECURSION_SCHEMA.md` semantics are reviewed.
- Use Leptos for the interactive application and SVG/Canvas for graph rendering; use Rust/WASM for client-side display-time operations only where useful.
- Keep heavy or ill-conditioned numerical work in the Rust engine/backend and return diagnostics with results.
- Do not use a graph layout algorithm as an implicit model transformation.

## Acceptance gates for the first interactive prototype

1. Selecting each of the three two-color windows reproduces the exact rational fixture.
2. Joint destination-duration probabilities sum to the marginal return-time PMF and preserve probability mass with an explicit tail.
3. For irreducible fixtures, the stationary law of the trace equals the base stationary law restricted to the observer window and renormalized.
4. Hidden states and the hidden-excursion contribution are inspectable.
5. The displayed matrix matches the engine output exactly to displayed precision.
6. An invalid/non-transient hidden block produces a visible warning and no plausible-looking fabricated matrix.
7. Raw-time and visible-time counters are both present.
8. Replaying a fixed seed/model digest is deterministic.
9. Keyboard navigation, labels, contrast, and non-color state cues are supported.
10. Initial responsiveness target: p95 under 50 ms for local interaction at 500 visible graph nodes on a stated reference machine; publish actual measurements and do not treat this target as a result.


## Additional interaction: closed-loop frame handoff

When a policy requests a subgoal or target frame, show three side-by-side distributions: high-level predicted target, low-level controller-predicted landing, and actual observed landing. Visualize the competence gap and attribute residuals to world model, controller, frame abstraction, or handoff transform. Display the controller version and compute budget that conditioned the handoff.

Provide a backward-reachability overlay from the requested goal/frame. Distinguish "predicted reachable" from "authorized to execute"; reachability never grants authority.
