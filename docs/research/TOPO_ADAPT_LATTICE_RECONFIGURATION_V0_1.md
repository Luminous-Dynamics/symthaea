# TOPO-ADAPT Lattice Reconfiguration v0.1

**Status:** bounded research reference and adversarial finite-state benchmark. Not production control software.

## Research question

A safe decentralized policy can become unsafe while being deployed. It is not enough for the source and target configurations to be safe independently: asynchronous per-agent installation can create a mixed configuration whose Cartesian action envelope is unsafe.

This work treats reconfiguration as a protocol with its own state and safety invariant. The certified object is not merely an endpoint policy or a list of safe modes. It is a route through certified local-action envelopes together with a receipt-bound migration procedure that keeps every accepted deployment prefix safe.

## Protocol

Each route edge is a transition from certified source rectangle S to certified target rectangle T. The coordinate-wise intersection B is the bridge.

1. **NARROW:** install each participant's bridge projection. Every partial deployment is a subset of S.
2. **ACK barrier:** every participant must acknowledge its exact bridge projection for the active model, route, edge, epoch, and restart generation.
3. **EXPAND:** install target projections. Every partial deployment is a subset of T.
4. **Target ACK barrier:** every participant must acknowledge its target projection before the next route edge can begin.

Every INSTALL checks the full current Cartesian envelope against the KCRV model. The verifier distinguishes safe partial progress from confirmed completion. An event cap or partition can stall progress but never implies success.

Each receipt binds the model digest, route digest, edge index, epoch, participant identity, projection digest, and restart generation. Duplicate installs preserve valid receipts. Stale or premature epoch/edge/generation/phase messages and ACKs for projections not yet installed are ignored without mutating state. Wrong model/route/projection digests and future epochs/generations are rejected. This avoids letting a harmless delayed packet poison an otherwise valid transaction.

## Restart proof

Let S = product(S_i), T = product(T_i), and B = product(S_i intersect T_i). All three rectangles are certified safe.

- During NARROW, each local projection is either S_i or B_i. Every mixed state is therefore a subset of S.
- During EXPAND, each local projection is either B_i or T_i. Every mixed state is therefore a subset of T.
- On restart during NARROW, revert the restarted participant to S_i.
- On restart during EXPAND, revert it to B_i.

The fallback is phase-specific, increments the participant generation, and invalidates its previous acknowledgement. The verifier rechecks the resulting Cartesian envelope before continuing.

This proof is conditional on a participant actually booting into the modeled checkpoint. It is not evidence of hardware persistence, crash consistency, message authentication, Byzantine resilience, or physical actuation safety.

## Actual finite-fixture evidence

The pinned KCRV model has 8 worlds and 64 world/action rows. The existing mode lattice enumerates 27 candidate rectangles, of which 19 are robustly safe. Only the all-repair joint action is unsafe in the full fixture.

Across all 342 ordered pairs of distinct safe modes:

- all 342 have a lattice route;
- 138 have a direct bridge and 204 require intermediate modes;
- route lengths are 1 / 2 / 3 edges for 138 / 180 / 24 pairs;
- the current shortest-hop protocol fixture expects 1,076 INSTALLs, 2,248 ACKs, and 3,324 control messages;
- it checks 4,008 event prefixes, expects zero unsafe prefixes, and exercises 2,248 one-at-a-time ACK-loss recoveries plus 9,972 restart-at-prefix/participant recoveries.

The protocol's naive-rollout negative control is exhaustive over all six agent-update orders for every ordered mode pair:

- 2,052 direct asynchronous update schedules;
- 1,668 remain safe at every prefix;
- 384 encounter an unsafe intermediate envelope (18.7%);
- 144 of 342 source/target pairs have at least one unsafe ordering;
- 198 pairs are safe under all six orderings;
- no pair is unsafe under all six orderings.

These counts are fixture-specific regression targets, not general scaling claims. The authored public Python tests use a separate one-world synthetic model for fast deterministic testing. The public verifier's full-fixture command binds the protocol benchmark to the repository's eight-world fixture. Exact-head Actions status is reported separately; skipped jobs are not passes.

## Comparison with current research and industry

These are direct comparators or adjacent performance references. Their tasks and guarantees differ, so they are not an apples-to-apples ranking.

| Work | Published capability | Consequence for our claims |
|---|---|---|
| Yang & Yoshida, *Generating Local Shields for Decentralised Partially Observable Markov Decision Processes*, PLACES 2026, DOI 10.4204/EPTCS.444.1 | Compiles a global shield process into a global Mealy machine and belief-style local Mealy shields with local safe-action outputs. | Decentralized local shield synthesis and action projection are established work. The narrower contribution here is safe migration between certified configurations. |
| Adalat et al., *Contract-Based Compositional Shielding for Safe Multi-Agent Reinforcement Learning*, arXiv:2606.14130 (2026) | Uses tuples of local LTL-safe obligations whose conjunction implies a global specification; evaluates six environments and 15 variants. It shows that factorized permissions can exclude safe coordinated team behaviour. | Static action rectangles are less expressive than temporal contracts. A contract-mode lattice is the strongest next paradigm shift. |
| R3R, *Decentralized Multi-Agent Collision Avoidance with Infinite-Horizon Safety*, IEEE ACC 2026, arXiv:2510.06436 | Reports asynchronous range-limited collision avoidance with infinite-horizon safety guarantees and simulations up to 128 Dubins vehicles. | Our finite three-agent model is not a competitor to continuous infinite-horizon physical control. We should test the migration protocol as a layer over such controllers. |
| Wei et al., *Verifiably Safe Decentralized Control via Event-Triggered Topology Switching*, arXiv:2611.23415 (17 Nov 2026) | Uses locally computable certificates to reconnect before a safety bound is reached and permits disconnection after recovering a stricter margin; evaluates a quadruple-tank system. | Strong comparator for intermittent communication. Our next version should make reconnection event-triggered using certified safety margins rather than always requiring a global barrier. |
| ARCS Lab MAPF research, updated November 2026 | Reports optimal/bounded-suboptimal/suboptimal MAPF solving for hundreds to thousands of agents within one minute; SILLM reports up to 10,000 agents and real/virtual robot validation. | We should not compete on path-planning throughput. Our target is a certified reconfiguration layer over planners and policies. |
| EPANET-Agentic, *Water Research* 293 (1 Apr 2026), DOI 10.1016/j.watres.2026.125433 | Reports 100% workflow task completion and tool-invocation accuracy on L-Town, C-Town, and Net3 simulation tasks, with human oversight for critical interventions. | Workflow success is not a hydraulic safety proof. The water-network lane must separately verify simulator execution, pressure, flow, reserves, and model provenance. |

Primary references:

- Yang & Yoshida: https://doi.org/10.4204/EPTCS.444.1 and https://arxiv.org/abs/2604.06873
- Adalat et al.: https://arxiv.org/abs/2606.14130
- R3R: https://arxiv.org/abs/2510.06436 and https://github.com/MarshallVielmetti/r3r_decentralized_gatekeeper
- Event-triggered topology switching: https://arxiv.org/abs/2611.23415
- ARCS Lab MAPF results: https://arcs-group.github.io/mapf/
- EPANET-Agentic: https://doi.org/10.1016/j.watres.2026.125433

## Paradigm shifts

### 1. From static action masks to local temporal contracts

A static action set cannot express commitments such as "agent B yields until agent A clears a corridor." Contract-based shielding shows how a tuple of local temporal obligations can certify global behaviour that independent local masks would reject.

Next research: make each lattice vertex a tuple of local LTL obligations (or compact automata), prove that their conjunction implies the global safety property, and migrate between contract tuples with the same bridge-and-ACK discipline. The central challenge becomes assume-guarantee composition and safe contract replacement, not just action-set intersection.

### 2. From policy deployment to a verifiable reconfiguration automaton

The reconfiguration protocol has state: installed local contracts, current phase, epoch, edge, restart generations, valid receipts, and connectivity. It deserves its own formal model. The next step is a TLA+/PlusCal or equivalent state-machine specification, then conformance tests that compare generated traces against the Python reference checker.

### 3. From fixed barriers to event-triggered communication

The current all-participant barrier is deliberately conservative. Combine local safety-margin certificates with a reconnect-before-boundary rule. An agent should communicate when its certificate predicts that the current partial configuration is approaching the boundary of its certified envelope, not simply on a fixed schedule. Compare directly against event-triggered topology-switching and R3R; do not trade safety for a communication-rate headline.

### 4. From shortest-hop routes to multiobjective route synthesis

A shortest path in number of mode edges need not minimize installations, acknowledgement traffic, recovery work, or temporary utility loss. Add weighted route objectives:
- projection installations and ACKs;
- expected reconnect and retry costs under a declared communication model;
- temporary loss of service progress while narrowed;
- restart recovery cost;
- risk margin and distance from the unsafe boundary.

Publish the Pareto frontier and preserve deterministic tie-breaking. Every selected path must still pass all edge and prefix checks.

### 5. From exhaustive rectangles to compositional symbolic synthesis

The candidate rectangle count is product_i(2^|A_i| - 1). The current three-agent/two-action case is small. Measure state-space growth before claiming scalability. Explore SAT/SMT, BDD/MDD, conflict-directed search, and assume-guarantee decomposition. Abstractions must preserve checkable counterexamples; caps must produce UNKNOWN, never a truncated success.

### 6. From Boolean safety to useful certified behaviour

Measure the fraction of the robustly safe joint-action relation retained by the certified contract library, worst-case service progress, and regret to a centralized safe upper bound. Optimize utility only subject to zero unsafe accepted prefixes. Do not conflate expected reward with hard safety.

## Benchmark contract and targets

| Dimension | Measurement | Target |
|---|---|---|
| Hard safety | Unsafe accepted prefixes; false safe certificates | 0 across exhaustive finite fixtures and mutation negatives |
| Safe-action coverage | Safe joint vectors represented by at least one certified mode/contract | 100% on fully enumerable fixtures; report uncovered safe vectors |
| Migration completeness | Completed routes / all safe ordered mode pairs | 100% under the declared eventual-delivery schedule |
| Asynchronous robustness | ACK loss, duplicates, stale/out-of-order messages, partitions, restart in both phases | 0 unsafe prefixes; all recoverable cases resume; unresolved cases remain safely partial |
| Communication | INSTALL, ACK, retry, reconnect, and restart counts, reported separately | Minimize without weakening safety |
| Runtime | Enumeration, route compilation, safety oracle p50/p95, peak memory | Establish pinned-hardware baseline before an industry comparison |
| Scale | Agents, actions/agent, observations, worlds, outcomes, rectangles and explored transitions | First exact scale gates: 10 agents x 2 actions and 6 agents x 3 actions; publish UNKNOWN when caps are reached |
| Utility | Worst-case service/reward retained and regret to centralized safe upper bound | Report the safety/utility frontier rather than a single score |
| Reproducibility | Model/route/projection digests, fixture version, exact command, independent evidence | 100% of reported runs carry reproducible inputs and receipts |

For stochastic MARL/control evaluations use matched seeds, paired bootstrap 95% confidence intervals, Holm correction for multiple comparisons, and leave-one-seed-out sensitivity. Do not average away a hard safety violation.

## Required baselines

1. Static certified source mode (no migration).
2. Naive asynchronous direct per-agent endpoint installation (all agent orders).
3. Atomic/barrier global switch (explicitly label the atomicity assumption).
4. Anchor-only handoff.
5. Shortest-hop lattice route.
6. Minimum-install and minimum-message routes.
7. Always-LOCKDOWN fallback.
8. Centralized joint shield / centralized safe upper bound where available.
9. Factorized local shield and contract-based shield where assumptions match.
10. For physical motion: R3R and applicable MAPF baselines. For water networks: EPANET/optimization and validated hydraulic control baselines.

## Running

From the benchmark root:

    python reference/verify_lattice_reconfiguration.py
    python -m unittest discover -s reference -p 'test_lattice_reconfiguration.py' -v

No production runtime or physical controller is modified by this research PR.
