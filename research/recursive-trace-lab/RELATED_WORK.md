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
