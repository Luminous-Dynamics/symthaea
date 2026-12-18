# TOPO-ADAPT: multi-step decentralized policy viability v0.1

**Status:** research specification and executable-fixture target; no solver implementation or empirical result is claimed  
**Issue:** [#14584](https://github.com/Luminous-Dynamics/symthaea/issues/14584)  
**Parent:** [#14349](https://github.com/Luminous-Dynamics/symthaea/issues/14349)  
**Depends on research definitions:** [#14318](https://github.com/Luminous-Dynamics/symthaea/issues/14318), [#14421](https://github.com/Luminous-Dynamics/symthaea/issues/14421)  
**Starting implementation:** [PR #14391](https://github.com/Luminous-Dynamics/symthaea/pull/14391)

## 1. Objective

Determine whether a finite graph-control system admits one tuple of decentralized local policies that preserves all declared safety, service, resource, deadline and recovery obligations over a finite horizon, when agents possess different private histories and receive communication only through explicitly modelled delivery events.

The v0.1 implementation target is deliberately bounded. It extends the semantic scope beyond #14391's one joint decision followed by terminal outcomes, but it does not claim to solve arbitrary Dec-POMDPs or general continuous-state control.

The key distinction is between:
- a physical state that admits some safe joint action;
- a global-information controller that can select that action;
- a tuple of local policies that can actually select compatible actions from their own information;
- a particular frozen tuple of local policies that survives every admitted branch;
- a protocol that makes a required continuation locally executable after actual message delivery.

These objects must be separately reported.

## 2. Ownership and reuse

- **#14318** owns graph-control belief-state viability for a common/public information state, including belief refinement from delivered observations and sensing outcomes. Reuse its exact finite-state and public-resource semantics where those assumptions hold. Do not pass its common belief to agents that do not actually possess it.
- **#14391** owns the bounded two-agent one-decision local-policy/message-table reference. It is the exact restricted-case baseline.
- **#14421 / #14423** own the viability-preserving disclosure frontier and protocol-cost queries.
- **#14395** owns paper-faithful stochastic reproduction of the Trombetta et al. ask-type broadcast-query algorithm.
- **#14394** owns regional composition, only after soundness against a monolithic exact reference.
- **#14205** owns persistent event/replay ordering, state receipts and cumulative resource ledgers.
- **#14247** owns communication topology switching and certificate-gated reconnect/fallback semantics.
- **#11349** contains useful finite-horizon policy-tree patterns, but is SAM/road-autonomy-owned. Reuse general formal insights only; do not clone its domain evaluator, runtime or evidence receipts.

## 3. Relevant literature and comparison discipline

The following works change the algorithmic comparison set:

1. Guvercin, Djouadi and Charalambous, *Existence of Nash Equilibria in Decentralized POMDPs with Delayed Sharing Patterns: A Dynamic Programming Approach*, arXiv:2612.10104 (6 December 2026), [arXiv](https://arxiv.org/abs/2612.10104). It derives decentralized best-response DPs for finite-horizon non-cooperative games with delayed sharing, using private and common information components / semi-separated sufficient statistics. This is an important information-state lead. Its Nash-equilibrium existence result is not automatically a robust cooperative viability theorem; only the compatible information-state construction should be investigated, with a separate proof for our quantifiers and objective.
2. Andriushchenko et al., *Search and explore: symbiotic policy synthesis in POMDPs*, *Formal Methods in System Design* 68 (2026), [DOI](https://doi.org/10.1007/s10703-025-00488-z). It combines belief-based and inductive finite-state-controller synthesis for a single-agent stochastic expected-reward POMDP. It motivates hybrid/anytime synthesis and memory-bounded controllers, but it is not a matched decentralized adversarial guarantee.
3. Wang et al., *DGSDC: Dynamic Graph Learning for Sparse and Directed Communication in decentralized multi-agent coordination*, *Knowledge-Based Systems* (5 September 2026), [DOI](https://doi.org/10.1016/j.knosys.2026.116484). It learns sparse directed communication graphs and global-state approximations for cooperative MARL. It is a strong learned communication baseline, but stochastic reward and communication efficiency do not establish exact worst-case viability.
4. Koops, Junges and Jansen, *Approximate Dec-POMDP Solving Using Multi-Agent A** (IJCAI 2024), [proceedings](https://www.ijcai.org/proceedings/2024/0745.pdf). Its use of clustered sliding-window memory, A* pruning and heuristics is a relevant scalability comparator for finite-horizon policy growth.

Do not claim novelty for decentralized policies, delayed-sharing information states, policy trees, finite-state controllers, common-information methods, or learned sparse communication. The testable contribution is an independently verifiable graph-control contract for the *joint* local-history, message-delivery, disturbance and resource semantics, together with a viability-specific synthesis/verification separation.

### Additional direct comparators identified in the 18 December 2026 audit

5. Hudák et al., *Finite-State Controllers for (Hidden-Model) POMDPs using Deep Reinforcement Learning*, AAMAS 2026, [arXiv:2602.08734](https://arxiv.org/abs/2602.08734). Lexpop trains recurrent neural policies, extracts finite-state controllers, evaluates those controllers formally, and iterates against worst-case hidden POMDP models. This is a strong synthesis/robust-model comparator. It is a single-agent POMDP controller unless extended; its hidden-model robustness does not itself solve decentralized local-history compatibility or message receipts.
6. Galesloot et al., *Pessimistic Iterative Planning with RNNs for Robust POMDPs*, ECAI 2025 proceedings published online in 2026, [DOI 10.3233/FAIA251391](https://doi.org/10.3233/FAIA251391). PIP/rFSCNet alternates pessimistic uncertainty-model selection and FSC optimization. This is a direct comparator for model uncertainty and worst-case policy performance, but it uses uncertainty sets over probabilistic transition/observation functions and is not the same as an all-outcomes adversarial decentralized communication game.
7. Soudijani and Dimitrova, *Synthesis of Communication Policies for Multi-Agent Systems Robust to Communication Restrictions* (2025), [arXiv:2505.13311](https://arxiv.org/abs/2505.13311). This is a particularly direct communication baseline: it synthesizes communication and joint-action policies together under restrictions on the number of agents allowed to exchange information. Their formulation assumes communicating agents exchange full current state information and uses an explicit information-exchange cost. TOPO-ADAPT must compare against this family, not claim first joint action/communication policy synthesis. The proposed distinction is executable per-agent local-history semantics, actual time-bounded delivery/receipt evidence, protected resource reserves, and exact robust continuation labels.
8. Chakraborty et al., *Synthesizing POMDP Policies: Sampling Meets Model-checking via Learning* (2026), [arXiv:2605.14440](https://arxiv.org/abs/2605.14440). Cplus combines sampling-based action queries, automata/FSC learning and model checking as a counterexample/equivalence oracle, with a relative-completeness condition for regular policies. This is an important hybrid synthesis architecture. Its probabilistic threshold-safety estimand must remain distinct from our finite adversarial-support viability labels.

The resulting synthesis tournament should therefore include:
- exact local-policy enumeration on tiny games (ground-truth oracle);
- a bounded FSC/policy-graph search;
- Lexpop-style neural candidate generation followed by FSC extraction;
- PIP/rFSCNet-style worst-case model selection and FSC optimization, where uncertainty semantics are matched;
- Cplus-style sampling/automata-learning plus exact counterexample checking;
- Soudijani–Dimitrova joint communication/action policy synthesis;
- approximate multi-agent A* / clustered-history policy search;
- DGSDC-style learned sparse directed communication.

These are not interchangeable algorithms. Report whether each baseline solves expected reward, reach-avoid probability, robust expected return over probability uncertainty sets, or exact all-disturbance viability. A comparison is valid only after the task, information, timing, action and cost semantics have been aligned.

## 4. Finite game model

For horizon (H), define a finite model with:

- physical states (x_t \in X);
- agents (i \in \{1,\ldots,n\}), each with its own action catalog (A_i) and observation alphabet (Z_i);
- state-dependent admissible joint-action relation (J_t(x) \subseteq \prod_i A_i);
- transition support for every admitted state/joint action, including every declared disturbance identity and successor;
- local observations produced after transition, with explicit observation delivery, age, expiry and missingness;
- directed message actions with sender, receiver set, payload class, send phase, delivery deadline, expiry and complete resource debit;
- channel state when delivery, queueing, duplication, ordering or future availability depends on past events;
- per-agent and shared resource ledgers, each with explicit visibility rights;
- safety, service, recovery, terminal and protected-reserve predicates;
- authority scope, configuration identity and validity interval where operational permission constrains an action;
- explicit finite bounds for horizon, states, actions, messages, branches, local histories and policy candidates.

An agent's local history (h_i(t)) contains only:
- its own past actions;
- its own observations actually delivered to it;
- messages actually delivered to it;
- acknowledgement/receipt events actually delivered to it;
- public signals that the model explicitly declares observable to that agent.

It does not contain evaluator state IDs, another agent's private observation, future disturbance identity, unobserved shared resources, intended messages, undelivered replies or acknowledgements it has not received.

Resource state may be public or private, but this must be declared field by field. An agent can condition on a remaining-budget value only when it receives that value under the model's observation contract. The evaluator may inspect the full ledger to check outcomes but must never pass it to the policy implicitly.

## 5. Decision and communication event order

The exact event order is part of the game definition and must be versioned. The proposed v0.1 order is:

1. **Message decision:** each agent chooses a message/request from its current local history.
2. **Channel resolution:** Nature chooses among every declared delivery, latency, loss, duplication and ordering outcome.
3. **Receipt update:** each agent appends only the payloads and receipts actually delivered before its control deadline.
4. **Control decision:** each agent chooses a local action from its local history plus those actually delivered events.
5. **Joint-action admission:** the evaluator checks whether the independently selected actions form an admitted joint action in the actual physical world and all information-consistent worlds.
6. **Physical transition:** Nature selects every declared disturbance successor; resource and maintenance debits are applied.
7. **Observation delivery:** each agent receives only its own declared observation and delivery receipts for the next decision.

A request/reply protocol requiring a second round must add an explicit communication phase or tick. There is no implicit zero-time reply. A message sent at step 4 cannot influence that step's action. A message received by one agent is not automatically known to another. An acknowledgement is known only to the parties that actually receive it.

For a fixed protocol with uncertain delivery, robust viability quantifies over every delivery trace admitted by the channel model. If a controller requires common transcript knowledge, the handshake must establish the necessary information structure and every round is charged. Do not infer common knowledge from broadcast semantics alone.

## 6. Strategy semantics

A deterministic local strategy is a sequence of causal maps:
- message choice from the agent's local history and current protocol phase;
- control action from the agent's local history and the transcript it actually received before the control deadline.

The same local history must always induce the same local decision, regardless of which hidden physical state, disturbance ID or evaluator branch produced it. A strategy may branch when that agent's own delivered observation or message history genuinely differs. It may not branch just because the evaluator distinguishes two hidden states.

A joint decentralized policy is a tuple of these local strategies. It is not a map from global state to joint action. A centralized policy is reported only as an information-rich upper bound, with its declared observation partition.

## 7. Two separate exact engines

### 7.1 Fixed-policy verifier

Input: a frozen tuple of local strategy tables and a complete finite game.

The verifier explores all reachable configurations:
[
c_t=(x_t,\ r_t^{shared},\ r_t^1,\ldots,r_t^n,\ q_t,\ h_1(t),\ldots,h_n(t)),
]
where (q_t) is explicit channel/protocol state and each (h_i) is that agent's local history.

At each event phase, it:
1. derives messages and actions solely from the frozen local histories;
2. enumerates all admitted channel outcomes;
3. updates only the histories of agents that receive an event;
4. checks joint-action admission;
5. enumerates every declared physical, observation and resource successor;
6. checks all safety, service, recovery, deadline, authority and reserve obligations;
7. continues until a declared terminal/goal or the horizon.

A positive result requires complete support enumeration and an inspectable policy witness. A known violation returns a minimal counterexample trace when available. Missing support, malformed transitions, unknown delivery semantics or cap exhaustion return UNKNOWN/unsupported, never positive viability.

### 7.2 Exact local-policy synthesizer

For admitted tiny games, enumerate or backtrack over *local prescriptions* indexed by reachable local histories. Policy selection is an OR choice; every admitted physical, disturbance, observation and delivery successor is an AND obligation.

Crucially, the search must assign one action to a local-history equivalence class, not one action per hidden world. The same agent-private history may occur in several global configurations and must receive the same decision in each.

The search may use explicit caps and fail-closed pruning. Its output is a complete local-policy tuple that is then passed to the independent fixed-policy verifier. The policy generator and verifier must not share their core policy-table construction or successor-enumeration routines.

### 7.3 Centralized and common-belief references

Reuse #14318's common/public-belief dynamic reference on the restricted case where all agents genuinely share the same public observation and resource information. This is a compatibility reduction, not a substitute for decentralized local histories.

Common-information/private-belief or semi-separated statistics may be explored for protocol classes with an explicit sharing pattern. Directed and asynchronous delivery does not automatically provide common information. Any compression theorem must identify exactly which messages, timestamps, acknowledgements and delivery events are common to all relevant agents.

## 8. Compact and anytime synthesis research

The eventual scalable direction should separate **candidate synthesis** from **exact admission**.

Investigate:
- finite-state controllers (FSCs) with explicit memory-node caps;
- hash-consing identical policy subtrees into DAGs;
- belief/common-information fragments combined with inductive FSC search;
- policy-graph search, branch-and-bound and admissible upper/lower bounds;
- observation-history quotienting by viability-preserving continuation signatures;
- antichain pruning for resource vectors, only where the model proves monotonicity;
- incremental synthesis that always retains the last fully verified controller.

A quotient over local histories must be computable from that agent's local history alone. It may merge two local histories only when doing so preserves all reachable viability obligations under the declared horizon, partner-information classes, delivery traces and disturbance support. A global evaluator may derive a candidate quotient offline, but the deployed agent's class assignment must not depend on hidden state or another agent's private history.

A bounded FSC guarantee is relative to the declared memory-node limit and controller class. It is not a complete solution to arbitrary local policy synthesis. Approximate or learned candidates are never admitted directly: they are independently checked, and an incomplete/unknown check cannot be promoted.

### Counterexample-guided viability synthesis (CEVS)

Investigate a counterexample-guided loop as a research track, not as a new authority runtime:

1. **Candidate generation:** a bounded exact search, FSC/policy-graph optimizer, or learned recurrent policy proposes a local controller. A neural controller is not itself the admitted artifact; extract a finite controller or otherwise produce a finite policy object within the verifier's accepted language.
2. **Freeze:** bind the candidate to the exact model, support, observation/communication protocol, horizon, authority and resource envelope.
3. **Independent verification:** the fixed-policy verifier checks the frozen local controller on all admitted branches. Positive means a complete verification receipt; a known violation returns a counterexample; incomplete support or cap exhaustion returns UNKNOWN.
4. **Counterexample reduction:** minimize the failing trace while retaining its semantic cause. Classify it as local-history aliasing, hidden-state leakage, incompatible joint action, missing/late/stale delivery, acknowledgement uncertainty, common-cause disturbance, reserve breach, deadline failure or unsupported successor.
5. **Refinement:** update candidate memory states, history partitions, message policy or admissible action restrictions so that the candidate distinguishes the failing local histories only when an agent can actually observe the distinction.
6. **Reverify:** every revised candidate is frozen and checked from the beginning. A prior certificate does not transfer across a changed controller, model, protocol, support, authority or resource envelope.
7. **Maintain a Pareto archive:** retain each independently verified candidate together with complete communication/compute/resource costs, option-preservation metrics and model digests. Do not use a weighted sum to hide violations.

The key refinement rule is local and causal: a counterexample may only justify a memory split if the affected agent can distinguish the histories using its own delivered observations/messages. The synthesizer may not repair a false-viable result by exposing evaluator world IDs or hidden disturbance labels.

CEVS should be compared with Cplus-style sampling/automata-learning/model-checking and Lexpop/PIP-style learned-to-FSC synthesis. The proposed research target is the combination of multi-agent private-history consistency, explicit communication-delivery traces, all-declared-disturbance viability, protected reserves and replayable counterexample receipts. CEGIS, FSC extraction and model checking are prior art; this combination is a falsifiable application and integration question, not a claim to have invented those methods.

Falsifiers:
- the same counterexample repeats after refinement because the refinement changes no policy-visible information;
- a candidate passes only by using forbidden hidden information;
- exact verification and candidate generation share logic in a way that allows a common-mode error;
- counterexample-driven refinement causes an unreported reduction in horizon/support or changes the objective;
- no verified candidate improves the complete cost/viability frontier over fixed-memory or simpler baselines.

## 9. Known-answer fixtures and mutation controls

Required fixtures:

1. **Two-stage coordination:** agents first choose a common safe hold action. At the next decision, one agent's private observation distinguishes two worlds. A timely decision-relevant message enables a compatible second-stage joint action.
2. **False clairvoyance:** two hidden worlds require incompatible joint actions, while one agent's local history is identical. A policy keyed by hidden world ID must be rejected.
3. **Late delivery:** the same payload arrives after the current control deadline; it cannot change the current action.
4. **Admitted message loss:** one delivery trace succeeds and one drops the payload; the protocol is non-viable unless both traces preserve an admissible continuation.
5. **Observation refinement:** local policy nodes may branch only when distinct policy-visible observations are actually delivered.
6. **History aliasing:** different physical states produce the same local history; local action must remain identical.
7. **Divergent private histories:** agents may choose different local actions after genuinely different local histories, but every resulting joint action must be admissible.
8. **Multi-step reserve exhaustion:** an early action is feasible but consumes a resource required for later recovery.
9. **Common-cause channel/plant failure:** one disturbance affects a physical link and the communication route together.
10. **Acknowledgement uncertainty:** receiver got a message but sender did not receive the ACK; the policy must be valid under the sender's remaining uncertainty.
11. **Public/hidden budget:** only explicitly delivered budget values can influence local policy decisions.
12. **Policy exhaustion before service failure:** no decentralized continuation exists while the current service predicate is still true.
13. **Recovery deadline:** recovery is physically possible but no admissible policy can complete it by the deadline.
14. **Permutation invariance:** state/action/observation/event input order changes do not change canonical results.
15. **Incomplete support or cap exhaustion:** UNKNOWN/unsupported, never viable.
16. **No communication needed:** if local policies already preserve every branch, unnecessary messages are not forced.

Mutation controls delete a delivery or ACK, delay a message beyond its deadline, merge two observation tokens, split a hidden state without an actual observation, add an adverse successor, alter a resource visibility flag, reduce protected reserve, revoke authority, or introduce a low-probability but admitted catastrophic branch. The result must change where semantically required.

## 10. Baseline tournament

All methods share identical dynamics, observation rights, action domain, horizon, disturbance support, communication model and complete resource accounting:

- #14391 one-decision oracle as the exact restricted case;
- #14318 common-belief DP on its valid shared-information restriction;
- exhaustive local-policy-tree enumeration on tiny games;
- decentralized no-communication local policies;
- periodic and full-AOH synchronization;
- #14421 fixed-width and decision-equivalence disclosure protocols;
- threshold/event-triggered communication;
- #14395 paper-faithful ask-type stochastic policy;
- memory-bounded FSC and policy-graph synthesis;
- approximate multi-agent A* / clustered-history methods;
- DGSDC-style learned sparse directed communication;
- centralized full-information and disturbance-clairvoyant controllers as upper bounds only.

Keep stochastic reward and exact adversarial viability in separate result namespaces. Action inconsistency, reward loss, service failure, joint-action invalidity and false-viable classification are not interchangeable.

## 11. Measurements and prospective gates

**Exact correctness**
- 100% independent-reference agreement on all admitted tiny games;
- zero false-viable outputs in exhaustive and mutation suites;
- zero hidden-state or undelivered-message leakage;
- complete enumeration of every declared physical, observation and delivery branch;
- witness and counterexample receipts.

**Scalability**
- maximum admitted horizon, agent count, observation branching and channel-state count;
- local-history count, joint-information-support size and policy-tree/FSC nodes;
- AND/OR nodes expanded, memoization hits, quotient compression ratio and memory;
- synthesis and verifier p50/p95/worst runtime;
- exact-tree versus bounded-FSC memory/coverage frontier;
- cap/unknown fraction, including all failed and timed-out cases.

**Operational capability**
- robust viable initial-state coverage and centralized-to-decentralized gap;
- viable first actions, continuation-policy classes and recovery-mechanism diversity;
- TTPE, trajectory TTEV, service-failure time and recovery-deadline exhaustion as distinct clocks;
- full communication, sensing, compute and reserve cost vectors;
- selective coverage/risk bounds for approximate controllers using independent episode/scenario units.

Prospective promotion gates:
1. Exact agreement with an independent trace/policy-table reference on all admitted tiny games.
2. Zero false-viable labels on exhaustive fixtures and mutations.
3. #14391 reproduced as an exact one-decision restricted case.
4. #14318 reproduced on its common-observation/common-resource restriction.
5. Every local policy input derived only from its actual local history and delivered events.
6. Common-information compression has protocol-specific proof obligations and exact cross-checks.
7. FSC results state their memory/controller-class restriction and pass exact verification.
8. Unmeasured costs remain UNKNOWN, never zero.
9. No SOTA superiority claim until preregistered, matched-cost results are positive across at least three held-out graph families.

## 12. Industrial transfer: water distribution

The comparison set must include both model-based and model-free real-time water control.

Villacres, Putri and Moazeni, *Data-driven, model-free control for reliable operation of water distribution systems: Implementation, benchmarking and validation*, *Water Research* 304 (1 October 2026), [DOI 10.1016/j.watres.2026.126295](https://doi.org/10.1016/j.watres.2026.126295), reports a 200-sample approach, under 4% MAPE in its studied cases, over 99% less data than MPC, and 90% lower computation on its small-scale WDS evaluation, with simulation, laboratory hardware and real-time validation. This is a serious practical baseline, although its reported estimands are not yet matched to multi-agent adversarial viability.

Use EPANET as the hydraulic reference and reproduce a named network before adding the decentralized controller. Compare model-free real-time control, model-based MPC, centralized robust planning and decentralized TOPO-ADAPT under identical demand profiles, service limits, sensing rights, actuation limits and compute deadlines. Report pressure, tank level and demand satisfaction together with recoverability, communication, reserve, model shift and false-viable outcomes.

## 13. Execution order and claim boundary

1. Freeze event ordering and local-history schema.
2. Add small multi-step known-answer games and an independent trace reference.
3. Implement the fixed-policy verifier before full policy synthesis.
4. Add exhaustive tiny policy-table synthesis and cross-check the independent implementations.
5. Verify the #14391 and #14318 restricted reductions.
6. Add FSC/anytime synthesis and quotient compression only after exact parity.
7. Reproduce #14395's stochastic baseline separately.
8. Add graph-family holdouts and later the hydraulic adapter.

This is a bounded finite graph-control research target. It does not establish a general scalable Dec-POMDP solution, universal policy minimality, calibrated failure probabilities, physical network safety, industrial qualification or SOTA superiority. All results are relative to the declared horizon, model support, local observation/message protocol, action class, authority and resource envelope.
