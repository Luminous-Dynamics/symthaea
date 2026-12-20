# TOPO-ADAPT Temporal Contract Switching v0.1

**Status:** bounded, executable research reference. Synthetic finite-state model. Not production control software, a deployed distributed protocol, or a general LTL contract synthesizer.

## Research question

Can a team replace one certified temporal contract with another while decisions are asynchronous, acknowledgements may be lost, and agents may restart—without allowing any intermediate combination of local permissions to violate the global safety invariant?

This extends the preceding TOPO-ADAPT work from static safe rectangles and acknowledged mode changes to stateful finite-memory contract automata. The prototype uses a shared capacity-one resource with three agents. A contract specifies a rotating priority order. The local shield for the current automaton state permits only the current cursor agent to enter; when the resource is occupied, only its holder may hold or exit.

The three pinned contracts are \`ABC\`, \`BCA\`, and \`CAB\`. Each automaton has six reachable configurations: three free-resource cursor states and three occupied-holder states. There are six directed contract transitions and 36 transition/state cases.

## Core design

The protocol is deliberately monotonic and uses a temporary bridge contract:

1. **NARROW:** replace each participant's source mask with a bridge mask. While the resource is free, the bridge permits only \`wait\`; while occupied, only the holder may \`hold\` and everyone else must \`wait\`.
2. **ACK barrier:** every participant must acknowledge the exact installed bridge projection for the current model digest, route digest, epoch, phase, and restart generation.
3. **EXPAND:** replace bridge masks with target-contract masks, again requiring exact per-agent acknowledgements.
4. **COMMIT:** the target contract becomes active only after all target acknowledgements are received.

The environment is frozen during the handoff: idle agents wait, and an existing holder holds. This is intentionally conservative. It creates a clear proof boundary and exposes the availability cost that a more permissive bridge synthesizer must reduce later.

### Why this preserves safety in the finite model

Let \`Mᵢˢ\` and \`Mᵢᵗ\` be agent *i*'s source and target local action masks at the fixed environment/automaton state, and let \`Mᵢᵇ\` be its bridge mask.

The verifier checks:

- Source contract safety: the Cartesian product of all source masks admits only safe transitions.
- Target contract safety: the Cartesian product of all target masks admits only safe transitions.
- Bridge containment: \`Mᵢᵇ ⊆ Mᵢˢ\` and \`Mᵢᵇ ⊆ Mᵢᵗ\` for every participant.

During NARROW, every asynchronous mixed profile is pointwise a subset of the source profile. Its Cartesian product therefore cannot admit an action that the certified source contract disallows. During EXPAND, every mixed profile is pointwise a subset of the target profile. The environment freeze ensures that the state used by those local certificates does not change while the masks are mixed. Consequently, every checked intermediate profile remains safe.

This is a finite-model argument, not a proof for arbitrary distributed systems. The code explicitly enumerates the local mask products and transition prefixes for the pinned fixture.

## Executed result on the pinned fixture

The local reference verifier and unit tests were executed in the working environment.

| Measure | Result |
|---|---:|
| Agents / temporal contracts | 3 / 3 |
| Directed contract transitions | 6 |
| Stateful transition cases | 36 |
| Naive direct-update schedules | 216 |
| Unsafe naive schedules | 54 (25%) |
| Two-phase install-order schedules | 432 |
| Bridge intermediate install prefixes checked | 1,296 |
| Unsafe bridge prefixes | 0 |
| Canonical protocol events / prefixes | 432 / 432 |
| ACK-loss trials / recoveries | 216 / 216 |
| Extra ACK retransmissions | 216 |
| Restart-prefix/participant trials / recoveries | 1,188 / 1,188 |
| Maximum restart-recovery control events in a trial | 19 |
| Conditional round-robin liveness cases | 9 / 9 |
| Unit tests | 15 passed |

The naive direct-update baseline enumerates every order in which the three participants replace their local source masks with target masks. In 54 schedules, the new priority holder becomes enabled before the old holder is disabled, so two independent local masks jointly allow two \`enter\` actions for a capacity-one resource.

The bridge protocol has a baseline cost of \`4N\` control events per transition: each of \`N\` agents receives one NARROW install and one NARROW ACK, then one EXPAND install and one EXPAND ACK. For \`N=3\`, that is 12 events per switch. The ACK-loss experiment records one lost transmission and one retry at each of the six ACK positions for every transition/state case. Install and ACK messages validate the explicit transaction epoch as well as model/route digest, phase, and restart generation; older epochs are ignored and future epochs are rejected. Restart trials include the restart and a stale-generation ACK attempt; old-generation ACKs are ignored.

The liveness check is conditional: when the currently authorized agent chooses to enter and every holder eventually exits, the cyclic priority automaton serves each participant once per \`N\` dispatches. It does not claim liveness under an agent that refuses to act, an indefinitely partitioned network, or an unfair scheduler.

## Paradigm shifts worth pursuing

### 1. Make contract migration a first-class protocol, not a policy reload

A policy version is not safe merely because both the old and new versions are individually safe. The transition between them must itself be certified. Treat the migration protocol, not the static endpoints, as the object of verification. This generalizes to robot task plans, distributed schedulers, fleet software rollouts, market mechanisms, and multi-agent AI policy updates.

### 2. Synthesize the least restrictive bridge

The current bridge is a quiescence barrier. It is safe but can reduce utilization. The next algorithm should synthesize a **maximally permissive common temporal contract** that preserves both source and target obligations while allowing safe work to continue. Optimize a Pareto objective over throughput, switch latency, communication cost, and proof size. A candidate must never trade away the invariant to improve availability.

### 3. Use compositional contracts and dependency graphs

The global product is the main scalability hazard. Derive local compatibility constraints from the agent/resource interaction graph, prove assume-guarantee contracts at separators, and compose the local certificates. Benchmark graph structure (degree, treewidth, cut size), not only agent count. Use symmetry reduction for repeated agents and cache certificates by contract-state digest.

### 4. Make uncertainty and communication explicit

Next versions should model bounded delay, reordering, burst loss, partitions, duplicate delivery, stale epochs, partial crash/restart, and recovery under an explicit eventual-delivery assumption. Communications must be budgeted in bytes/tokens and measured as p50/p95/p99 latency—not only message counts. When evidence is insufficient, the protocol returns \`UNKNOWN\` and retains the last certified safe mode.

### 5. Connect symbolic contracts to continuous safety envelopes

The finite resource fixture is a protocol test, not a robotics result. The next physical benchmark should combine a temporal contract with a control-barrier or verified backup-controller envelope. A contract may assign roles and reservations; a local barrier certificate or Simplex baseline protects continuous dynamics between communication events.

## Relationship to the state of the art

- **Adalat et al., *Contract-enabled Communication for Safe Multi-Agent Reinforcement Learning* (arXiv:2612.00538, December 2026).** This is the closest comparator: finite local-history shields, assume-guarantee contracts, a strict team communication budget, seven communication-sensitive environments, and experiments up to ten agents. Its episode-selected contract is fixed for that episode; it identifies unreliable communication and mid-episode contract switching as open directions. This PR targets that transition problem. We do not claim to outperform its reward or training results. https://arxiv.org/abs/2612.00538
- **Adalat et al., *Contract-Based Compositional Shielding for Safe Multi-Agent Reinforcement Learning* (arXiv:2606.14130, 2026).** Establishes temporal local obligations whose conjunction certifies a global safety objective. This PR studies dynamic replacement of those obligations, not the initial contract-shield synthesis problem. https://arxiv.org/abs/2606.14130
- **Yang & Yoshida, *Generating Local Shields for Decentralised Partially Observable Markov Decision Processes* (PLACES 2026).** Establishes process-algebra/automata compilation and projection into local history-dependent shields under partial observation. Local shielding itself is not claimed as novel here. https://doi.org/10.4204/EPTCS.444.1
- **Wei et al., *A Scalable Decentralized Event-Triggered Topology-Switching Protocol for Verifiable Safety in Multi-Agent Systems* (arXiv:2611.21513, November 2026).** A relevant communication-topology comparator with local certificates and a reported reduction from topology-dependent exponential computation to linear complexity for its control setting. It addresses estimation-error safety and connectivity switching, not temporal-contract replacement. https://arxiv.org/abs/2611.21513
- **Distributed Simplex Architecture for multi-agent systems.** A runtime-assurance comparator using local verified backup controllers and control-barrier-function switching logic. The intended future combination is temporal-contract coordination above a physical runtime-assurance layer. https://doi.org/10.1016/j.sysarc.2022.102702
- **Large-scale MARL benchmark survey (2026).** Identifies the lack of one benchmark that simultaneously covers scale, heterogeneity, communication constraints, asynchronous decisions, attrition, and physically grounded dynamics. A multi-track benchmark is more credible than one headline agent-count number. https://www.sciencedirect.com/science/article/pii/S221065022600249X

The credible novelty target is therefore narrower and stronger: *certified mid-execution temporal-contract reconfiguration under asynchronous faults*, with independently checkable intermediate-state evidence. The current artifact is a finite prototype for that hypothesis, not yet a peer-reviewed result or a multi-environment comparison.

## Benchmark plan and target gates

| Dimension | Required reporting | Stretch target |
|---|---|---|
| Safety | False-safe contracts; unsafe intermediate profiles; invariant violations | Zero false-safe results and zero unsafe accepted prefixes across exhaustive finite fixtures |
| Liveness | Starvation, time to re-enable, fairness assumptions | Bounded round-robin service under explicit fairness/dwell bounds |
| Reconfiguration | Success rate, switch latency, event prefixes, restart recovery | 100% recovery for every injected single-fault case; explicit bounds for multi-fault cases |
| Communication | Messages, bytes/tokens, retries, p50/p95/p99 latency | \`O(N+E)\` for sparse interaction graphs, with measured constants; no unmetered broadcast |
| Availability | Quiescence duration, throughput lost during a switch | Improve over the stop-the-world bridge while retaining zero unsafe prefixes |
| Synthesis | Wall time, peak memory, explored states, certificate size | Exact result or fail-closed \`UNKNOWN\`; exploit symmetry and graph decomposition |
| Robustness | Delay, reorder, loss, partition, crash, stale/corrupt messages | Exhaustive bounded schedules at small N; statistical fault sweeps at larger N |
| Generalization | Distinct environments and physical dynamics | Reproduce on the seven communication-sensitive domains used by the closest contract-shield comparator, then add a continuous-control track |

Recommended scale ladder: 3 agents (exhaustive protocol and model checking), 5 and 8 agents (larger schedule/fault sweeps), 10 agents (direct comparison with the current communication-aware contract-shield scale), then 20/50/100 agents using sparse interaction graphs and compositional verification. A factorially exhaustive agent-install ordering is only feasible at small N; larger tests must use partial-order reduction, symmetry, symbolic exploration, or clearly labelled sampling.

Required baselines: fixed episode contract; naive direct local-mask replacement; factorised local shield; central serialized reconfiguration; quiescent bridge (this PR); maximal-permissive synthesized bridge (future); and a local barrier/verified-backup controller on the continuous track.

## Limitations and evidence boundary

- The environment is an abstract single-resource transition system, not a physical robot, traffic, microgrid, or real-world distributed deployment.
- All agents are assumed to know the protocol phase and to have local masks represented in the fixture. This does not yet solve arbitrary partial observability or malicious participants.
- The bridge freezes the resource. Throughput loss and switch latency are not yet benchmarked.
- One lost ACK at a time and restart at every finite protocol prefix are tested; arbitrary partitions, Byzantine behavior, simultaneous multi-agent crashes, and unbounded repeated loss are not.
- The tests prove behavior of this Python reference on this finite model. They do not constitute a mechanized TLA+/Ivy/Lean proof, an exact-head GitHub CI pass, or production Rust integration.
- \`UNKNOWN\` at an event cap is not success. No partial verification result is promoted to a safety certificate.

## Running

From \`tools/topo-adapt-benchmark\` after these files are integrated:

\`\`\`sh
python reference/verify_temporal_contract_switching.py
python -m unittest discover -s reference -p 'test_temporal_contract_switching.py' -v
\`\`\`

The verifier uses only the Python standard library and the pinned fixtures.
