# Intermittent coordination windows and safe mode switching — v0.1

**Status:** finite protocol-trace checker built on rollout-closed KCRV profiles. It does not implement a network stack, consensus, authenticated messages or a controller runtime.

## 1. Paradigm shift

The deployment problem is not simply whether the fully decentralized policy is safe or the coordinated policy is safe. In intermittently connected systems, the system moves among states:
- local fallback;
- partial installation;
- fully installed but unconfirmed;
- fully confirmed;
- partial reversion after restart.

The actual installed set and the coordinator's ACK knowledge are different variables. An agent may have installed a new profile while its ACK is lost. The coordinator can be conservatively uncertain even though all agents have switched. Conversely, an old ACK must not certify a new profile digest.

The key safety rule is inherited from PR #14606: every installation subset must already be proven robustly viable. The protocol checker then rechecks the actual mixed profile after each event. Safety is not conditioned on the coordinator believing that all peers have switched, and it does not require common knowledge.

## 2. Bounded v0.1 model

Three agents A/B/C use the candidate and fallback profiles from the three-agent KCRV fixture:
- candidate: A repairs, B repairs, C holds;
- fallback: all hold;
- the all-subsets rollout checker certifies every possible installed subset before protocol traces are admitted.

Event types:
- LINK_UP / LINK_DOWN;
- INSTALL(agent, candidate_digest);
- ACK_RECEIVED(agent, candidate_digest);
- ACK_LOST(agent, candidate_digest);
- RESTART(agent), which reverts that agent to fallback.

Installation is idempotent. An installation is permitted only while the link is up and only for the current candidate digest. An ACK requires that the corresponding agent currently has the candidate installed and the digest matches. A stale/mismatched ACK is rejected. Restart removes the agent from the installed and acknowledged sets.

After every accepted event, the checker constructs the actual mixed local-policy profile and runs the parent KCRV universal verifier across all declared worlds and outcomes.

## 3. Distinguish actual state from coordinator knowledge

The protocol tracks two sets:
- installed S: agents actually using the candidate profile;
- acknowledged K: agents for which the coordinator has received an ACK for this exact candidate digest.

ACK_LOST leaves the agent in S but not in K. RESTART removes the agent from both. The coordinator declares FULLY_CONFIRMED only when S and K both contain all agents.

Therefore:
- all agents can be installed while the coordinator is not fully confirmed;
- a missing ACK is not interpreted as a failed install;
- an ACK is not assumed to establish common knowledge;
- a stale ACK cannot certify a new version.

This v0.1 model assumes the event source correctly distinguishes a delivered ACK from a lost ACK. It does not prove a physical network delivers events as declared.

## 4. Frozen known-answer traces

Seven traces cover:
1. LINK_UP, install and ACK for all agents, then LINK_DOWN;
2. all three installs occur, but every ACK is lost;
3. one install occurs, followed by partition;
4. all install and ACK, then one agent restarts and reverts;
5. stale/mismatched ACK rejected;
6. INSTALL while link is down rejected;
7. ACK before installation rejected.

Results:
- all fully admitted trace transitions remain robustly viable;
- the full successful window reaches FULLY_CONFIRMED;
- all installs with lost ACKs do not reach FULLY_CONFIRMED;
- partial install and restart remain safe because rollout closure covers their mixed states;
- stale or invalid events are rejected without granting activation status.

The checker returns UNKNOWN_PROTOCOL for unsupported events or trace-cap exhaustion. It does not convert incomplete event processing into a complete protocol proof.

## 5. Safety vs. liveness

Safety is checked for each actual installation subset after every accepted event. Liveness is separate.

Eventual full coordination requires assumptions not proved by this finite trace checker:
- link-up windows recur;
- eligible repeated install and ACK messages are eventually delivered;
- agents do not restart forever;
- profile versions persist correctly across restart;
- retry and rollback policies do not oscillate indefinitely.

Without these fairness assumptions, the checker makes no liveness guarantee. A permanently safe fallback is not considered successful task completion.

## 6. Research and industry comparison

Recent work suggests a better benchmark taxonomy:

### Local shield synthesis
Yang & Yoshida (PLACES 2026) compile global shield specifications into local Mealy shields and decompose safe joint actions into local Cartesian products. This remains the baseline for observation-local safe action sets; no novelty is claimed for it.

### Complete centralized planning
CBS* (Yehoshua, Felner & Stern, arXiv:2612.24166, 15 Dec 2026) targets completeness and optimality, including detection of unsolvable MAPF instances. This is a centralized feasibility/optimality upper bound, not a decentralized execution method.

### Scalable decentralized execution
GCP+DLC (Salanova, Mahulea & Montijano, arXiv:2603.26684) separates prioritized geometric A* from decentralized FIFO vertex authorization at execution. Its reported scale (up to 1,000 agents) is conditional on a geometric-feasibility assumption. It is a strong execution baseline, but its queue semantics and feasibility condition must be matched.

### Intermittently semi-decentralized planning
RS-SDA* (Al-Husseini et al., IJCAI 2026) uses time-varying centralization when communication is available, with offline planning interleaved with online search. It is the closest high-level comparator to coordination-window mode switching. Its search objective and model assumptions differ from KCRV's exact worst-case profile/rollout contract.

### Safe fallback / contingency control
Studt & Schildbach's decentralized contingency MPC (arXiv:2608.30874, 2026) formalizes feasible fallback maneuvers under local sensing and constrained communication. It is a complementary control baseline, especially for recovery and recursive feasibility.

### Statistical evaluation integrity
Yu et al., D-HAT-TP (Applied Sciences, 3 Dec 2026, DOI 10.3390/app162312026) report corrected scenarios, eight independently trained policy seeds, fixed paired evaluation episodes, seed-bootstrap confidence intervals and multiple-comparison correction. They also disclose how a focal-agent identity pooling defect and a wrapper correction changed conclusions. We should adopt those evaluation checks rather than compare headline scores alone.

References:
- Local shields: https://arxiv.org/abs/2604.06873
- CBS*: https://arxiv.org/abs/2612.24166
- GCP+DLC: https://arxiv.org/abs/2603.26684
- RS-SDA*: IJCAI 2026 proceedings, https://www.ijcai.org/proceedings/2026/
- Contingency MPC: https://arxiv.org/abs/2608.30874
- D-HAT-TP: https://www.mdpi.com/2076-3417/16/23/12026

## 7. Benchmark tournament

Run distinct baseline classes on matched environment/observation/action definitions:
1. local fallback only;
2. local Mealy shield P1/P2;
3. periodic synchronization;
4. event-triggered coordination windows with preverified rollout-closed profiles;
5. RS-SDA*-style intermittent centralization / online resynchronization;
6. GCP+DLC-style prioritized planning and decentralized FIFO execution;
7. contingency MPC-style safe fallback;
8. CBS* centralized complete/optimal upper bound.

Report:
- unsafe actual-subset transitions (target zero);
- shield failure / no-safe-action frequency;
- fallback time and progress loss;
- time/coordination windows to FULLY_CONFIRMED under stated fairness;
- ACK loss, stale messages, retries, bytes and switching overhead;
- completion and time-to-completion;
- restart and rollback recovery;
- planning and verification time, memory, agent count and state growth;
- paired seed confidence intervals for stochastic MAPF; deterministic model-checking outcomes remain exact finite labels.

Do not compare CBS* optimality, GCP+DLC scale, RS-SDA* runtime, local-shield collision rates and KCRV viability labels as interchangeable metrics.

## 8. Reproduction

From repository root:
    python3 tools/topo-adapt-benchmark/reference/verify_intermittent_coordination.py
    python3 -m unittest discover -s tools/topo-adapt-benchmark/reference -p 'test_intermittent_coordination.py' -v

The implementation uses the parent KCRV and rollout verifier modules. No Cargo, PRISM, external solver or physical simulator is required for this finite reference.

## 9. Scope exclusions

- Three agents and one precomputed candidate/fallback pair.
- Finite explicit event traces, not arbitrary continuous-time communication.
- No cryptographic authenticity, trusted transport, consensus or synchronized activation.
- No eventual-delivery guarantee or fairness proof.
- No controller runtime, field actuation, MAPF baseline reproduction, EPANET hydraulic execution or industrial safety case.
