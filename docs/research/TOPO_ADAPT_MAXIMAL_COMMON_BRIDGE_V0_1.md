# TOPO-ADAPT Maximal Common Temporal Bridge v0.1

**Status:** bounded executable research reference, synthetic finite-state model. This is a state-correspondence and shield-synthesis experiment, not a production migration protocol or a proof for arbitrary multi-agent systems.

## Research question

The initial temporal-contract switching protocol uses a deliberately quiescent bridge. It blocks new entries while the source and target priority cursors disagree and forces an active resource holder to `hold` until the transaction completes. Can we derive the greatest set of local actions that is simultaneously admitted by both the source and target contracts, and preserve safety as the paired contract automata advance?

## Greatest common shield

For agent `i`, let `Sᵢ(s)` be its source-contract action mask at source automaton state `s`, and `Tᵢ(t)` its target-contract mask at target state `t`. Define

`Cᵢ(s,t) = Sᵢ(s) ∩ Tᵢ(t)`.

Every local action mask admitted by both endpoint contracts must be a subset of this intersection. Therefore, if the Cartesian product of the intersections is safe under both transition systems, `C` is not merely maximal by action count: it is the **greatest common local shield** under pointwise set inclusion. No other simultaneously admitted local shield can permit an additional action without contradicting at least one endpoint mask.

The verifier checks the full intersection under both endpoint transition relations. It then explores every joint action combination from every paired state reachable from the fixture's six initial source states for each directed contract pair. Source and target automata evolve in parallel under the same joint action.

## What changes

The earlier bridge allowed only `hold` for an active resource owner. The greatest common bridge also allows that owner to `exit`. For the three cyclic rotations `ABC`, `BCA`, and `CAB`, the source and target automata agree on the successor after an active holder exits. Their cursor states therefore align, and the successor agent may enter under both contracts. Thus the bridge can drain in-flight work and continue safe service after state alignment; it is not forced to remain quiescent.

When a free-resource source/target pair has different cursors, the intersection permits only `wait`, so it blocks new work until the cutover resolves the priority difference. When cursors align, it permits exactly the common cursor to enter. This gives a state-aware bridge that distinguishes safe continuation from genuine contract disagreement.

## Executed results

The Python reference and fixture were executed locally:

| Measure | Result |
|---|---:|
| Directed contract transitions | 6 |
| Initial paired contract-state cases | 36 |
| Safe common profiles under both contracts | 36 / 36 |
| Unsafe common profiles | 0 |
| Quiescent bridge action permissions across initial cases | 108 |
| Greatest common bridge action permissions | 126 |
| Additional local action permissions | 18 (+16.7%) |
| Active-holder exit cases newly enabled | 18 / 18 |
| Reachable paired automaton states | 54 |
| Common joint-action profiles exhaustively checked | 90 |
| Safe joint-action profiles | 90 / 90 |
| Paired state-transition edges checked | 90 |
| Misaligned idle state pairs (no entry) | 18 |
| Aligned idle state pairs (one entry permitted) | 18 |

The +16.7% figure is a count of enabled local actions over the initial finite cases, **not** a measured throughput improvement. The stronger observation is structural: an active holder may complete its current operation without violating either contract, and the resulting cursors align for all 18 active-state transition cases in this fixture.

## Safety argument and scope

At a paired state `(s,t)`, each common mask is a subset of both endpoint masks. If both endpoint contracts are safe for every joint vector in their mask products, then the intersection product is also admitted by both. The verifier checks every vector and follows the resulting paired successors. In this fixture the product is tiny and exhaustive exploration visits 54 reachable paired states and 90 joint-action profiles with no unsafe transition.

This conclusion depends on the specific transition structure. The three priority orders are rotations of the same cyclic order, so after a holder exits the successor is identical in both automata. An arbitrary pair of temporal contracts may not have this property. General synthesis must either find a state relation/bisimulation-like correspondence or conservatively block actions when the paired successors cannot be certified.

Other limitations:

- One capacity-one resource and three homogeneous agents only.
- Fully observable paired automaton state; no partial observation or message delays in this bridge-only artifact.
- No Byzantine participants, corrupted state, or physical dynamics.
- This is not yet wired into the NARROW/ACK/DRAIN/EXPAND distributed transaction from the parent work.
- No formal TLA+/Ivy/Lean proof, production Rust runtime, or GitHub Actions pass is claimed.

## Research next step

Integrate the greatest common shield with an asynchronous migration transaction. Use versioned paired-state receipts; each accepted environment step must advance both source and target automata from the same observed joint action. Require every agent to acknowledge the same paired-state digest before expanding permissions. If any state update, receipt, or correspondence proof is missing, preserve the last certified mask or return `UNKNOWN`. Add delay/reorder/loss/restart sweeps and compare against the quiescent bridge on throughput, transition latency, communication bytes, recovery, and certificate size.

The key research hypothesis is **state-correspondence-aware reconfiguration**: the transition between contract versions can preserve useful work whenever their local transition systems admit a common safe evolution, instead of imposing a blanket stop-the-world pause.


## SOTA and industrial comparison boundary

### Research comparators

- **Adalat et al., *Contract-enabled Communication for Safe Multi-Agent Reinforcement Learning* (arXiv:2612.00538, November 30, 2026).** The closest current comparator combines local-history shields, assume-guarantee contracts, and strict team communication budgets. It evaluates 18 variants across seven communication-sensitive environments, up to ten agents. The paper chooses a contract per episode; this experiment instead studies whether a currently executing team can move safely between contract versions. This is a different research axis, not evidence of superior reward or scale. https://arxiv.org/abs/2612.00538
- **Klukas & Neary, *Assume/Guarantee Contracts for the Compositional Multi-Agent Reinforcement Learning of Heterogeneous Teams* (arXiv:2611.19078, November 14, 2026).** This work models subtask automata, timeouts, success-probability requirements and dispatch, and supports substitution of heterogeneous agents and contract reuse. Its evaluation reports 100% final success over three benchmarks and five seeds, and substantially lower CPU training-loop times than its comparators. This is important for heterogeneous assignment; the present experiment isolates a different question: safe intermediate permissions while replacing the active contract. https://arxiv.org/abs/2611.19078
- **Adalat et al., *Contract-Based Compositional Shielding for Safe Multi-Agent Reinforcement Learning* (arXiv:2606.14130, 2026).** This establishes compositional local temporal obligations whose conjunction implies the global safety specification. Initial contract synthesis is prior work; the research target here is safe stateful evolution between already-selected obligations. https://arxiv.org/abs/2606.14130
- **Qin et al., *Event-triggered multi-agent coordination in directed graphs: An intermittent control approach* (ISA Transactions, January 2026).** This asynchronous, aperiodic UAV coordination method introduces a minimum time between triggered events and reports physical multi-UAV experiments. It is a communication-efficient control baseline, not a temporal-contract migration protocol. https://doi.org/10.1016/j.isatra.2025.11.046

### Industrial comparison

This benchmark is not a certification result and does not currently satisfy a machinery or functional-safety standard.

- **ISO 13849-1:2023** defines principles and requirements for the design and integration of safety-related parts of control systems, including software. A future deployment would need to identify the safety-related control functions and their required performance level, then demonstrate the complete implementation and integration—not infer compliance from a policy-level invariant. https://www.iso.org/standard/73481.html
- **IEC 61508** requires hazard analysis and specifications for both the safety functions and their safety-integrity requirements. Its integrity measures concern dangerous failure probability/frequency and a lifecycle of evidence; finite model checking is one possible technical measure, not a substitute for that lifecycle. https://www.iec.ch/functional-safety/faq
- **IEC 62443** addresses cybersecurity of industrial automation and control systems across the lifecycle, including system risk assessment, security requirements, component requirements, access control, network segmentation, monitoring, and response. Contract digests and epoch fencing are useful protocol ingredients, not a cybersecurity assessment or certificate. https://www.iec.ch/blog/understanding-iec-62443

The correct deployment boundary is a supervisory coordination layer above independent safety-related control functions. A physical system must retain its certified interlocks, safe-state behavior, watchdogs, and emergency-stop path if the contract coordinator is unavailable, compromised, partitioned, or returns `UNKNOWN`.

### Evidence required before an industrial claim

A serious industrial evaluation must add: hazard analysis and safety-function allocation; required PLr/SIL and the corresponding safety case; response-time and worst-case execution-time bounds; fault-detection and diagnostic coverage; FMEA/FMECA and fault-tree analysis; common-cause and independence analysis; safe-state and restart validation; cybersecurity threat modelling and IEC 62443 zone/conduit controls; signed versioned updates and rollback; and hardware-in-the-loop fault injection. A larger simulation benchmark cannot replace these artifacts.

The current maximal-bridge result is a structural prototype: 18 additional local action permissions across the enumerated initial cases, including 18 safe holder-exit cases, with zero unsafe profiles in the finite paired-state exploration. It is not a measured throughput gain, latency improvement, PL/SIL rating, or production readiness claim.


### Liveness caveat: safety intersection can deliberately deadlock

For a free resource whose source and target cursors disagree, the common intersection contains only \`wait\` for every agent. That is safe, but it is a stuttering state: the bridge-only transition relation cannot align the cursors by itself. This experiment therefore establishes a greatest **safety-compatible** local intersection for the fixed state pairing, not a greatest liveness-preserving controller.

A deployable protocol must add a separately certified cutover rule. One candidate is: once every participant has acknowledged the exact common-state digest and the resource is confirmed free, advance the transaction epoch and install the target contract's designated initial cursor. No action may be enabled during that boundary. The distributed protocol must prove that all participants agree on the same free-state observation and target epoch before the target mask is expanded. If that common commit cannot be established, remain in the certified wait state or return \`UNKNOWN\`; do not silently choose a target cursor.

This adds a required next benchmark: bounded progress to commit under an explicit fairness and delivery assumption, plus a timeout policy that cannot weaken safety. Report deadlock/stuttering separately from unsafe behavior.
