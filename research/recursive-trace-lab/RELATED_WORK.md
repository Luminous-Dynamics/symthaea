# Related work and positioning

## Trace Logic and Recursive Trace Logic

- **Hoffman and collaborators, 2025, _Traces of Consciousness_ (preprint):** Markov-kernel trace operation, observer windows, and trace-chain mathematics. Treat publication status and the source arithmetic discrepancy documented in `VALIDATION.md` carefully.
- **Trace Institute, 2026, _A Science of Reality: Observers, Interfaces, and Traces_ (whitepaper):** proposes a Policy Level over state-space changes and a Meta-policy Level over policies, with further recursion. This is the conceptual target for the recursive model layer, not evidence that all application-level benefits are proven.
- **Trace Institute, 2026, _Trace Logic and Theory of Computation_ (working paper):** develops connections to transducers and visible/hidden complexity accounting. Its exact rational color-chain example is the v0.1 regression fixture. [Working paper PDF](https://traceinstitute.org/papers/working/trace-logic-and-computation.pdf).

## Closest competing or complementary methods

### Markov aggregation and lumpability

Classical lumpability asks when a partitioned or aggregated Markov chain preserves Markov behavior. Approximate lumpability relaxes exact equality. This is essential related work because both approaches change a state description. They are not identical to first-return trace: trace selects a subset and compresses excursions through its complement; lumpability groups states into partition blocks and asks for quotient dynamics. Compare both on matched tasks and identify the conditions where they coincide.

### Options and hierarchical reinforcement learning

Sutton, Precup, and Singh (1999), “Between MDPs and semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning,” formalizes options as temporally extended actions and the induced semi-Markov decision process. MAXQ, Option-Critic, FeUdal Networks, HIRO, and more recent learned option/state-abstraction methods are important baselines. They already address hierarchies, temporal abstraction, and policy-over-options. RTL's possible distinction is explicit dynamics over observer windows / state-space transformations and recursive selection of the transformation policy. That distinction must be formalized and shown to provide measurable value.

### Active inference

`pymdp` supports discrete-state active-inference models, policy inference, and a JAX-first implementation with accelerator-friendly execution, JIT, autodiff, and batched rollouts. Symthaea already contains FEP/active-inference machinery. RTL Lab should integrate by adapters and run a fair baseline comparison; it should not reimplement active inference by default. [pymdp documentation](https://pymdp-rtd.readthedocs.io/en/main/).

### Formal verification

A public Lean 4 / Mathlib repository, [velvetmonkey/trace-logic-lean](https://github.com/velvetmonkey/trace-logic-lean), is a relevant independent formalization of finite Markov-kernel traces and trace composition. The Rust lab complements, rather than replaces, proof-assistant work: it provides executable numerical experiments, fixtures, performance measurements, and interactive exploration. Formal theorem statements should eventually be cross-checked against Lean definitions.

## Rust implementation ecosystem

- `faer`: high-performance dense linear algebra candidate.
- `sprs`: sparse matrix representations and sparse operations candidate.
- `nalgebra`: general-purpose Rust linear algebra and useful small/medium dense baseline.

The dependency-free solver in v0.1 is a transparent reference, not a performance claim. Later backends should be differential-tested against it and against exact rational fixtures.

## Potential differentiation

The strongest credible differentiator is not “a nicer graph” or “another hierarchical agent.” It is a rigorous end-to-end research stack with:

1. first-return semantics and explicit existence conditions;
2. typed, versioned recursion over state-space transformations;
3. visible and raw temporal/resource accounting;
4. exact and approximate execution with error bounds;
5. independently auditable policy-selection provenance;
6. reproducible comparisons to lumpability, HRL, POMDP, and active-inference baselines;
7. a visualization that exposes the mathematics, assumptions, uncertainty, and hidden cost.


## Additional 2025–2026 comparators

### Non-stationary and contextual bandits

Garivier and Moulines (2008/2011) analyze discounted UCB and sliding-window UCB for abruptly changing reward distributions, with regret bounds matching a lower bound up to logarithmic factors under piecewise-stationary assumptions. See [arXiv:0805.3415](https://arxiv.org/abs/0805.3415). Contextual/non-stationary GLM bandits provide a closer baseline when frame utility depends on context, belief state, or task features; see [arXiv:2003.10113](https://arxiv.org/abs/2003.10113).

The current pilot's UCB baselines are intentionally simple LCB/UCB-style selectors. They should not be described as theorem-faithful reproductions until the exact algorithmic confidence terms and tuning are implemented.

### Formal approximation bounds for Markov reduction

The 2025 paper *Formal error bounds for the state space reduction of Markov chains* derives error bounds for transient distributions under state reduction, including aggregation/lumpability relations. This matters for any future extension from exact subset traces to approximate feature projections. DOI: [10.1016/j.peva.2024.102464](https://doi.org/10.1016/j.peva.2024.102464).

### Current active-inference and distributional-RL tooling

- **pymdp 1.0:** JAX-first active inference, compiled/batched rollouts, autodiff, accelerator execution, and model-fitting workflows. [Release notes](https://pymdp-rtd.readthedocs.io/en/main/development/release-notes/).
- **Value Flows (ICLR 2026):** flow-based modeling of the full future-return distribution, with reported evaluation on 37 state-based and 25 image-based tasks. [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d11731354c5e446df4e050a89df78522-Abstract-Conference.html).

Value distributions and first-return duration distributions are complementary. RTL should retain the latter and integrate with, not replace, strong value/risk estimators.


## Late-2026 hierarchical world-model competitors

- **Q-Shaped Options (2026-10-08):** different state abstractions across hierarchy levels, trained through low/high-level Q functions. [arXiv:2610.12135](https://arxiv.org/abs/2610.12135).
- **STAC (2026-10-04):** constrained optimization of temporal abstraction boundaries to avoid premature replanning and stale persistence. [arXiv:2610.05473](https://arxiv.org/abs/2610.05473).
- **H-JEPA (2026-10-05):** end-to-end hierarchical action-conditioned JEPA models with different latent spaces and temporal strides. Its reported Visual AntMaze result rises from 18% to 73% for a three-level hierarchy. [arXiv:2610.06805](https://arxiv.org/abs/2610.06805).
- **LAPA (2026-12-02):** learns where the actual low-level agent lands, correcting the competence gap between offline high-level subgoal predictions and deployed controller outcomes. [arXiv:2612.04158](https://arxiv.org/abs/2612.04158).
- **FoBA (2026-12-11):** adds backward goal-conditioned anchors and calibrated reachability to hierarchical world-model planning, with reported large gains on hard tasks. [arXiv:2612.19224](https://arxiv.org/abs/2612.19224).
- **Online Policy-Wise State Abstraction with Free Energy (2026-09-30):** parallel full-state and binary-masked learners share replay; free-energy-based selection chooses which abstraction learner acts. DOI: [10.1109/TNNLS.2026.3735939](https://doi.org/10.1109/TNNLS.2026.3735939).

The novelty bar is therefore high. Hierarchical latent spaces, value/free-energy-based abstraction selection, and stable boundaries already exist. RTL's potential contribution must lie in typed distinctions among trace/quotient/observation transforms, joint destination-duration kernels, controller-conditioned handoffs with non-arrival mass, and a verified adaptive controller that improves on these baselines.
