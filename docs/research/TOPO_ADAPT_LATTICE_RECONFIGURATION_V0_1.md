# TOPO-ADAPT Lattice Reconfiguration v0.1

**Status:** bounded research reference and adversarial finite-state benchmark. Not production control software.

## Research contribution

The safe-mode lattice discovers rectangular local-action envelopes whose full Cartesian products pass the KCRV verifier. This extension makes safe reconfiguration part of the certified object.

A route is a sequence of already-verified safe modes. Each route edge uses two phases:

1. **NARROW:** move local projections from the source rectangle to the coordinate-wise intersection bridge.
2. **EXPAND:** move from the bridge to the target rectangle.

Every accepted INSTALL checks the complete current Cartesian envelope against the KCRV world/action/outcome table. No participant may expand until every participant has acknowledged its exact bridge projection for the current route, edge, epoch, model digest, and restart generation. Every target projection must be acknowledged before advancing to the next edge.

The protocol distinguishes a safe partial deployment from a completed deployment. ACK loss, a network partition, or an event cap can stall progress but never counts as confirmation.

## Restart proof obligation

Let the certified source mode be S, the target mode be T, and the coordinate-wise bridge be B = S intersect T.

- During NARROW, each installed projection is either its source set or its bridge set. Since B_i is a subset of S_i, every mixed deployment is a subset of S and therefore remains safe.
- During EXPAND, each installed projection is either its bridge set or its target set. Since B_i is a subset of T_i, every mixed deployment is a subset of T and therefore remains safe.

Thus the restart fallback is phase-dependent:

- During NARROW, revert the restarted participant to its source projection.
- During EXPAND, revert the restarted participant to its bridge projection.

The restarted participant increments its generation and invalidates old ACKs. The resume scheduler re-installs or re-attests the required projection before the barrier can advance. This proof assumes the participant can actually boot into the specified local checkpoint; no hardware persistence or crash-consistency claim is made.

## Evidence from the finite three-agent relation

The KCRV relation has 8 worlds and 64 world/action rows. For the constant local action-envelope projections considered by the lattice, there are 7 safe joint action vectors; only all-repair is unsafe.

The prior mode-lattice enumeration gives 19 safe rectangles and 342 ordered source/target pairs. This protocol layer compiles every pair to a bridge path and exercises exact ACK, loss, link, generation, and restart semantics.

The committed fixture pins the KCRV model digest and known answers for:

- 342 completed mode-pair transactions;
- path lengths 1 / 2 / 3 across 138 / 180 / 24 routes;
- 1,076 INSTALL messages and 2,248 ACK messages;
- 4,008 event prefixes checked, with zero unsafe prefixes;
- one lost-ACK trial for every expected ACK, all recovered;
- restart trials at every reachable nonterminal event prefix for every participant, all recovered.

These counts are finite fixture-specific regression targets, not general scaling claims. The authored unit suite uses a separate one-world synthetic model for fast deterministic testing. The public verifier's full-fixture command is the authoritative check against the pinned eight-world KCRV model.

## Comparison with current research and industry

The following are direct comparators or adjacent performance references. The tasks and guarantees differ, so these numbers must not be presented as an apples-to-apples ranking.

| Work | Demonstrated capability | Implication for this programme |
|---|---|---|
| Yang & Yoshida, *Generating Local Shields for Decentralised Partially Observable Markov Decision Processes*, PLACES 2026, DOI 10.4204/EPTCS.444.1 | Compiles a global shield process into a global Mealy shield and projects belief-style local Mealy shields. | Local shield synthesis and safe local-action projection are established work. Our current contribution is the deployment/reconfiguration protocol over certified modes, not shield synthesis itself. |
| Adalat et al., *Contract-Based Compositional Shielding for Safe Multi-Agent Reinforcement Learning*, EUMAS 2026 / arXiv:2606.14130 | Certifies tuples of local LTL-safe obligations using circular assume-guarantee reasoning; evaluates six environments and 15 algorithmic variants. | Our action rectangles are less expressive than temporal contracts. The next paradigm shift is to make the lattice's vertices certified local contract tuples rather than static action sets. |
| R3R, *Decentralized Multi-Agent Collision Avoidance with Infinite-Horizon Safety*, IEEE ACC 2026 / arXiv:2510.06436 | Reports asynchronous, range-limited nonlinear-agent collision avoidance with infinite-horizon guarantees and simulations up to 128 Dubins vehicles. | Our finite three-agent model is not a competitor to a physical infinite-horizon controller. A later adapter should evaluate the reconfiguration layer over R3R-like dynamics. |
| Wei et al., *Verifiably Safe Decentralized Control via Event-Triggered Topology Switching*, arXiv:2611.23415 | Uses locally computable certificates to decide when agents reconnect/disconnect under intermittent communication while maintaining a barrier bound. | A strong comparator for communication policy. Our ACK/bridge protocol should eventually add safety-margin-triggered communication, not assume continuous connectivity. |
| ARCS Lab MAPF results, updated November 2026 | Reports optimal/bounded-suboptimal/suboptimal MAPF methods for hundreds to thousands of agents within a minute; SILLM reports up to 10,000 agents. | Do not claim superiority in path-planning throughput. The target is safety-preserving policy/configuration migration layered over planners. |
| EPANET-Agentic, *Water Research* 293 (2026), DOI 10.1016/j.watres.2026.125433 | Reports 100% workflow task completion/tool invocation across L-Town, C-Town, and Net3 tasks, with human oversight for critical interventions. | Workflow success is not a hydraulic safety guarantee. Our water-network lane must separately verify simulator execution, pressures, flows, reserves, and model provenance. |

Primary references:

- Yang & Yoshida: https://doi.org/10.4204/EPTCS.444.1
- Adalat et al.: https://arxiv.org/abs/2606.14130
- R3R: https://arxiv.org/abs/2510.06436 and https://github.com/MarshallVielmetti/r3r_decentralized_gatekeeper
- Event-triggered topology switching: https://arxiv.org/abs/2611.23415
- ARCS Lab MAPF results: https://arcs-group.github.io/mapf/
- EPANET-Agentic: https://doi.org/10.1016/j.watres.2026.125433

## Paradigm shifts and next research

### 1. From action masks to certified local contracts

A static action set cannot express promises such as "agent B remains in a yield state until agent A clears the corridor." Contract-based shielding demonstrates that such commitments can recover safe coordinated behaviours that unilateral masks discard.

Next: represent each lattice vertex as a tuple of local temporal obligations, with a product automaton and a global safety proof. The lattice edge then becomes a contract reconfiguration, not merely a set intersection. Certification must establish that the conjunction of local obligations implies the global safety specification.

### 2. From safe endpoints to safe reconfiguration traces

A rollout is a dynamical system in its own right. Its state includes each participant's installed contract, current phase, epoch, generation, and valid receipts. The safety property must hold over every prefix of that reconfiguration trace.

This PR provides the finite-state reference for that idea. Later work should formalize the protocol in TLA+, PlusCal, or an equivalent model checker and compare the implementation trace semantics against the formal model.

### 3. From fixed barriers to certificate-driven communication

The current protocol uses an all-participant bridge barrier. This is deliberately conservative. A later design may use locally computed safety margins to decide when a participant needs to reconnect, while preserving the same no-unsafe-prefix invariant. Compare against event-triggered topology-switching work; do not trade safety for a communication-rate headline.

### 4. From exhaustive rectangle enumeration to compositional and symbolic synthesis

The number of candidate rectangles is:

\[
\prod_i (2^{|A_i|}-1).
\]

The current three-agent/two-action instance is small. Measure state-space growth before claiming scalability. Explore BDD/MDD representations, SAT/SMT encodings, assume-guarantee decomposition, and conflict-directed search. Any abstraction must retain independently checkable counterexamples and fail closed when incomplete.

### 5. From Boolean safety to useful safe behaviour

Measure how much of the safe joint-action relation the certified contract library makes available, not just whether at least one safe mode exists. Optimise retained progress/reward, worst-case service, mode count, migration cost, and communication cost subject to zero unsafe accepted prefixes.

## Benchmark plan and targets

| Dimension | Required measurement | Initial target |
|---|---|---|
| Hard safety | Unsafe accepted prefixes; false safe certificates | 0 across exhaustive finite fixtures and negative controls |
| Completeness | Safe joint-action coverage by certified modes/contracts | 100% on enumerable fixtures; report uncovered safe vectors |
| Reconfiguration | Completed routes / all safe ordered pairs | 100% under the stated delivery schedule |
| Fault tolerance | ACK loss, duplicate/reordered events, partitions, stale epochs, restart in both phases | 0 unsafe prefixes; all recoverable cases resume; unresolved cases remain safely partial |
| Coordination cost | INSTALL, ACK, retry, restart, and reconnect counts | Report separately; minimise without weakening safety |
| Runtime | Enumeration time, route compile time, verifier p50/p95, memory | Establish a pinned-hardware baseline before setting SOTA claims |
| Scale | Agents, actions/agent, local observation classes, worlds, outcomes, candidate rectangles | First exact target: 10 agents × 2 actions; next: 6 agents × 3 actions; publish caps and UNKNOWN outcomes |
| Utility | Retained safe progress/reward and regret to centralised safe upper bound | No hidden safety/utility trade-off; compare paired runs with 95% CIs |
| Reproducibility | Model/route/projection digests, fixture version, exact test command, independent checker | 100% of reported runs carry reproducible evidence |

For stochastic control/MARL evaluations, use matched environment seeds, paired bootstrap 95% confidence intervals, Holm correction for multiple comparisons, and leave-one-seed-out analysis. Safety counterexamples are reported exactly; do not average away a violation.

## Baselines required before any superiority claim

1. Static certified mode with no migration.
2. Naive asynchronous per-agent update.
3. Atomic/barrier global switch.
4. Existing anchor-only handoff.
5. Shortest-hop lattice route.
6. Minimum-message / minimum-install route.
7. Always-LOCKDOWN fallback.
8. Centralised joint shield / central safe upper bound where available.
9. Factorised local shield and contract-based shield where their assumptions match the environment.
10. For physical MAPF, an applicable R3R or standard MAPF planner baseline; for WDNs, EPANET/optimisation and validated control baselines.

## Running

From the benchmark root:

    python reference/verify_lattice_reconfiguration.py
    python -m unittest discover -s reference -p 'test_lattice_reconfiguration.py' -v

No runtime control path is changed by this research PR.
