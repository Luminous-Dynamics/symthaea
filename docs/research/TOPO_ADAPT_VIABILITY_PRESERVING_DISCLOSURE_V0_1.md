# TOPO-ADAPT: viability-preserving minimal disclosure frontier v0.1

**Status:** research specification; no implementation or empirical result is claimed  
**Issue:** [#14421](https://github.com/Luminous-Dynamics/symthaea/issues/14421)  
**Parent:** [#14349](https://github.com/Luminous-Dynamics/symthaea/issues/14349)  
**Related reproduction:** [#14395](https://github.com/Luminous-Dynamics/symthaea/issues/14395)

## 1. Research objective

Determine the least decision-relevant information that agents must disclose, to whom, by when, and with what delivery evidence so that a robust decentralized continuation remains executable under the declared finite game, disturbance support, authority and resource envelope.

The target is not maximum information, minimum entropy, or expected reward per message. It is the minimum *complete protocol cost* needed to preserve at least one admissible decentralized policy tree.

The proposed research object is the **viability-preserving disclosure frontier (VPDF)**. **Robust viability communication complexity (RVCC)** names constrained queries against that frontier. It is deliberately not one universal scalar.

The central hypothesis is that many communication protocols transmit more private history than the control decision requires. A receiver may need only a decision-equivalence class that distinguishes hidden situations requiring different viable joint actions. Conversely, a message can greatly reduce state uncertainty while changing no viable action or continuation.

## 2. Prior art and claim boundary

This work does not claim to invent communication complexity, value of information, information-theoretic decentralized control, or information-structure feasibility.

Relevant comparators:

1. Wong, *Control Communication Complexity of Distributed Control Systems*, SIAM Journal on Control and Optimization (2008), [10.1137/060664720](https://doi.org/10.1137/060664720). Foundational control-specific communication complexity.
2. Dobbe, Fridovich-Keil and Tomlin, *Fully Decentralized Policies for Multi-Agent Systems: An Information Theoretic Approach* (2017), [arXiv:1707.06334](https://arxiv.org/abs/1707.06334). Uses information-theoretic tools to reason about decentralized policies and restricted communication.
3. Trombetta, Capello, Shell and Rossi, *Asking for Information by Evaluating the Communication and Coordination Trade-Off in Multi-Agent POMDPs*, IEEE Robotics and Automation Letters 11(8), 9144–9150 (2026), [10.1109/LRA.2026.3703246](https://doi.org/10.1109/LRA.2026.3703246). The paper-faithful expected-reward broadcast-query reproduction belongs to #14395. Its stochastic reward and communication results must remain separate from exact adversarial viability.
4. Zhu and Leonard, *A Framework for Reliable Deployment and Monitoring of AI Decision Systems Under Partial Observability*, Applied Sciences 16(10), 4917 (14 May 2026), [10.3390/app16104917](https://doi.org/10.3390/app16104917). Establishes feasibility/deployability limits caused by fixed observation structures. The proposed extension here concerns dynamic multi-agent protocol choice, delivery uncertainty, finite-horizon continuation, resources and adversarial disturbances.
5. Book and Bradley, *Robust Multi-Agent Pursuit with Preemptive Communication via Reachability-Based Control Barrier Functions* (2026), [Max Robotics publication](https://www.max-robotics.com/en/research/publications/cmvax6xv8002fpz0c8ygb5rai). Adjacent preemptive-communication work; only a matched comparator if a compatible plant, disturbance and safety contract can be established.

The contribution to test is narrow: exact, independently checked characterization of the protocol-cost frontier for preserving decentralized robust viability under explicit local information and message-delivery semantics.

## 3. Model and information semantics

Let a finite-horizon game be described by:

- hidden physical/resource world state (x_t);
- finite set of possible worlds (B_t) consistent with the declared evidence;
- (n) agents with local action/observation histories (h_i(t));
- agent-specific action catalogs and authorization scopes;
- a local observation map for each agent;
- an admissible joint-action relation;
- finite adversarial disturbance support;
- transition, terminal, service and recovery predicates;
- cumulative per-agent and shared resource ledgers;
- decision, communication and recovery deadlines.

A protocol (P) is a collection of local, causal rules. An agent's message or action may depend only on its permitted local history and the transcript it has actually received by that decision time. It may not depend on evaluator-only state, another agent's private observation, a future disturbance label, a message that was merely sent, or a receipt that has not arrived.

Every communication event has an explicit record:

- sender and intended receiver(s);
- payload class and encoded payload;
- send time, delivery time and expiry;
- byte count and resource debit;
- delivery outcome (delivered, delayed, dropped, duplicated, reordered or stale);
- acknowledgement send/delivery status, when used;
- configuration/model revision and authority under which disclosure occurred.

Message intent is not message delivery. Delivery is not necessarily known by the sender. An ACK is not automatically common knowledge: the sender may not know that the ACK arrived, and another agent may not know what the sender knows. The exact local information sets induced by all admitted delivery/ACK traces must be evaluated. A finite protocol may use a prepare/acknowledge/commit exchange, but every round and timeout is charged. A timeout selects only a previously declared fallback that is admissible under every still-possible information state.

If the network model admits unbounded delay or loss, no finite deadline guarantee may silently assume eventual delivery. For the initial finite benchmark, bound message events, rounds and delivery traces explicitly; cap exhaustion is UNKNOWN/unsupported.

## 4. Robust decentralized viability under a protocol

For protocol (P), define (K^D(P)) as the set of initial information/resource states for which there exists a decentralized policy tree satisfying all declared obligations.

For every hidden world and every admitted disturbance and communication-delivery trace:

1. each local decision uses only that agent's available information at the decision deadline;
2. the locally selected actions compose into an admissible joint action;
3. every declared physical successor remains within the required constraint/continuation set;
4. cumulative message, action, maintenance, sensing, compute and disturbance debits respect all per-agent and shared budgets;
5. the protected terminal and recovery reserves remain intact;
6. action and recovery deadlines are met; and
7. authority is valid for the exact action, configuration, scope and interval.

A centralized-information kernel (K^C) is an information-rich upper bound, not a deployable controller. The no-communication kernel (K^D(arnothing)) is a lower reference. The existence of a viable centralized joint action does not imply that local agents can select it.

A positive report must include an inspectable policy-tree witness and the exact information/delivery transcript. A negative result should include a counterexample trace when available. Unsupported model states, missing receipts, expired authority, stale messages, or solver-cap exhaustion return UNKNOWN/unsupported, never positive viability.

## 5. VPDF and RVCC

Let the set of protocols preserving viability from initial information state (B) be:

[
\mathrm{VP}(B)=\{P\mid B\in K^D(P)\}.
]

Each protocol has a cost vector, not an arbitrary weighted sum:

[
C(P)=(
b_{tx},b_{rx},r_{round},\ell_{max},c_{compute},
e_{measured},d_{shared},R_{terminal}
).
]

The exact coordinates depend on what the environment can measure. Unknown physical energy remains unknown; message bytes are not silently converted to joules; abstract paper communication units remain abstract.

The **VPDF** is the nondominated set of complete cost vectors for protocols in \(\mathrm{VP}(B)\). Publish the raw vectors and the protocol witnesses. Pareto hypervolume is optional and requires a frozen normalization and reference point.

**RVCC** is a family of constrained queries, for example:

- minimum worst-case transmitted bytes subject to maximum latency (L) and remaining reserve at least (R);
- minimum round trips subject to byte budget (B) and decision deadline (D);
- minimum worst-case latency subject to a fixed communication/energy budget;
- whether any protocol preserves viability under the full declared resource envelope.

If no admissible protocol exists within the constraints, report infeasible. If the search is capped or evidence is incomplete, report UNKNOWN/unsupported. Do not confuse those outcomes.

## 6. Decision-equivalence and minimal sufficient disclosure

The core research object is a quotient over private histories.

A candidate equivalence relation may group two histories only if substituting one for the other preserves the same set of viable continuation obligations for every reachable receiver information cell, protocol transcript, admissible disturbance successor and declared horizon. Similar state estimates, equal entropy, or equal currently optimal actions are not sufficient criteria.

The relation is relative to the declared:

- model and disturbance support;
- controller/policy class;
- horizon and decision deadlines;
- action and joint-feasibility semantics;
- message protocol and delivery model;
- resource envelope; and
- authority/disclosure scope.

A message is *viability-sufficient* only when actual delivery and transcript reconstruction leave at least one exact decentralized continuation and every outcome of that continuation satisfies the reference. Minimal disclosure is optimized only among such messages/protocols.

The quotient must be checked against an unquotiented policy-tree reference. The quotient may not expose evaluator-only labels, use inaccessible state information, or authorize a sender to disclose fields outside its rights. Where data minimization is required, compare the smallest authorized action-equivalence token with full AOH/history transmission.

The first implementation should prefer an independently verifiable exhaustive quotient on tiny games over an approximate learned compressor.

## 7. Exact fixture corpus

Each fixture should publish its hidden-world set, observation partitions, action-compatibility relation, message protocol, delivery/ACK traces, complete cost vector, policy-tree witness or counterexample, and independently authored expected result.

P0 fixtures:

1. **No disclosure needed:** every hidden world in the current local-information cell admits one common viable joint action.
2. **One-bit disclosure restores viability:** two worlds require mutually exclusive joint actions; a timely one-bit equivalence class permits local agents to coordinate.
3. **Full AOH versus quotient:** both preserve the same robust continuation set, but the quotient has a strictly lower byte count.
4. **High entropy, no viability value:** a message reduces uncertainty but changes neither the viable action set nor continuation set.
5. **Low entropy, decisive value:** one bit separates states with incompatible safe joint actions.
6. **Wrong recipient:** a large message reaches an agent without the needed observation; no viability is restored.
7. **Late delivery:** the message arrives after the commitment deadline and has no effect on the current decision.
8. **Uncertain delivery:** sender cannot distinguish delivery from loss; every still-possible local information state is evaluated.
9. **ACK loss:** receiver has the message but sender lacks acknowledgement; either the policy is safe under both receipt possibilities or the declared fallback is selected.
10. **Partial request/reply:** one reply arrives and another is missing; a partial AOH cannot be treated as a complete joint belief.
11. **Communication/reserve conflict:** extra rounds consume resources needed for recovery; the viability-first protocol rejects them.
12. **Privacy/authority constraint:** raw history disclosure is unauthorized, but a permitted coarse decision-equivalence token suffices.
13. **Stale disclosure:** payload was accurate when sent but is no longer valid for the current state/configuration.
14. **Common-cause outage:** a shared disturbance affects both physical service and communication; dependence is preserved.
15. **Horizon dependence:** the same disclosure suffices for a short horizon but not for a longer continuation; scope is explicit.
16. **Out-of-support/cap exhaustion:** UNKNOWN/unsupported, never positive viability.

Mutation controls should delete an ACK, advance a delivery past its deadline, alter a receiver's observation partition, add an adverse successor, change an authority revision, reduce the reserve, and inject a low-probability but admitted catastrophic branch. Every mutation should either change the exact result or be proven irrelevant by the reference.

## 8. Baselines and matched comparisons

All methods must share the same game, action rights, observation privileges, disturbance support, horizon and total resource accounting.

- no-communication local policies;
- fixed periodic AOH synchronization;
- full AOH/history exchange;
- fixed-width compressed disclosure;
- event/threshold-triggered communication;
- paper-faithful Trombetta et al. ask-type broadcast-query controller (from #14395);
- ACOM and APJC, reproduced or explicitly labelled adaptations;
- exact VPDF/RVCC protocol enumeration on tiny games;
- centralized full-information DP and clairvoyant disturbance policies as upper bounds only;
- robust distributed MPC or reachability/CBF-based preemptive communication only where a matched plant and safety contract exist.

Keep the original stochastic reproduction lane separate. Preserve reward, communication frequency, action inconsistency and runtime definitions from the IEEE paper. Action inconsistency is not a physical safety label. Evaluate joint-action admissibility, service impact, recoverability and robust viability as separate metrics.

DEPLOY-RL is an adjacent certification comparator, not a communication baseline. Its false-go estimand and selective policy coverage are not interchangeable with exact adversarial false-viable classification. Similarly, robust distributed MPC chance-constrained results must not be presented as identical to finite adversarial-support labels.

## 9. Measurements

Primary measurements:

- exact (K^D(P)) set agreement and false-viable count;
- centralized-to-operational viability gap;
- VPDF cost coordinates and protocol witness;
- sent/received bytes, rounds, worst-case latency, retries and measured energy;
- compute work and enumeration/certificate size;
- delivery, ACK, stale, dropped, duplicated and missing-message rates;
- viable-action breadth, continuation-policy classes and recovery-mechanism diversity;
- protected reserve before/after each protocol;
- policy-exhaustion time (TTPE) and trajectory time-to-exit-viability (TTEV), separately;
- service-failure time and recovery-deadline exhaustion, separately;
- worst-agent and system-level outcomes.

Secondary measurements:

- uncertainty/entropy reduction, never used as a proxy for viability;
- expected reward, regret and published action-inconsistency metrics;
- disclosed fields / authorized-field count;
- abstention/fallback rate and selective coverage.

Statistical results must use independent episodes/scenarios as the unit. Repeated ticks from one trajectory are not independent samples. Report paired intervals, all failures/unknowns/timeouts, frozen seeds, exact benchmark digests and full cost-accounting completeness.

## 10. Hypotheses and falsifiers

- **H1:** On admitted tiny games, the decision-equivalence quotient preserves the exact viable continuation set of full-history exchange while reducing at least one communication-cost coordinate.
- **H2:** The VPDF identifies cases where entropy reduction has zero viability value and cases where a small message restores viability.
- **H3:** Explicit delivery/ACK uncertainty rejects false coordination accepted by an instantaneous/reliable-message abstraction.
- **H4:** At matched complete resource cost, a viability-gated disclosure method improves the viability/communication Pareto frontier over the paper-faithful ask-type, periodic and fixed-width baselines on held-out graph families.
- **H0:** The quotient creates a false-viable result, fails to reduce any cost coordinate, or is dominated by simpler protocols after charging all rounds, compute, latency and reserve.

Set effect-size targets after a labelled pilot and before confirmatory evaluation. Do not pick a favorable normalization after seeing results.

## 11. Prospective qualification gates

These are targets, not achieved results.

1. 100% agreement with an independently authored unquotiented policy-tree reference on all admitted tiny games.
2. Zero false-viable outputs over exhaustive delivery/ACK traces and mutation controls.
3. Every positive result includes an inspectable policy-tree witness and transcript.
4. Every quotient is cross-checked against the unquotiented reference; no hidden-state leakage.
5. Complete protocol cost accounting, or an explicit UNKNOWN marker for each unavailable coordinate.
6. No probability pruning in the exact adversarial lane.
7. No weighted scalar blending of reward, safety, bytes, joules, latency and reserves.
8. Positive paired matched-cost results on at least three held-out graph families before any superiority claim.
9. Stale, incomplete, unsupported, capped and authority-invalid states never become positive.
10. Synthetic graph results remain synthetic until a calibrated domain model and independent domain validation are completed.

## 12. Execution order

1. Audit #14391 one-way message semantics and #14395 broadcast-query semantics; preserve the latter as a paper-faithful stochastic baseline.
2. Define the unquotiented finite protocol game and independent reference.
3. Implement the known-answer fixtures and action/continuation tables.
4. Add the decision-equivalence quotient only after reference semantics are stable.
5. Compare quotient and full-history protocols on the exact VPDF.
6. Add delay, loss, ACK, common-cause and churn traces as separately versioned protocol variants.
7. Add ask-type, periodic, threshold, fixed-width and no-communication arms.
8. Integrate with #14364 option-retention and #14394 regional composition only after exact agreement.

## 13. Industrial transfer boundary

Water distribution remains a plausible first transfer, but only after exact synthetic protocol semantics and independent policy-tree references are qualified. Use a validated hydraulic engine such as EPA EPANET for the physical layer; a max-flow graph is not a hydraulic twin. Reproduce named benchmark-network simulator outputs before adding agents, communication constraints, uncertainty, or viability optimization.

The transfer layers remain separate:

- physical model and calibration;
- observations/communications and their delivery evidence;
- decentralized operational policy and resource contracts;
- independent viability/authority checks;
- downstream actuation and independently verified outcomes.

## 14. Claim boundary

This specification is a bounded synthetic benchmark proposal. It does not establish general communication complexity bounds, universal minimality, privacy guarantees, real network performance, physical infrastructure safety, industrial qualification, or SOTA superiority. Every result is relative to the declared model, support, protocol class, controller class, horizon, authority and resource envelope.
