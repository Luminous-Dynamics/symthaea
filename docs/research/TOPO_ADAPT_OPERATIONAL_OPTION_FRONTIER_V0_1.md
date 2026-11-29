# TOPO-ADAPT: operational future-option frontier v0.1

**Status:** research specification; no implementation or empirical result claimed  
**Parent:** #14123 — TOPO-ADAPT-001  
**Composes:** #14249 / PR #14290 exact finite-state viability; #14318 belief-state viability and sensing; #14349 decentralized operational viability; #14205 sequential replay; #14247 communication switching  
**Related prior art:** #11291 observation-constrained future-option preservation (SAM domain); #11349 observation-conditioned policy-tree recoverability. Reuse their formal/evidence patterns where applicable; do not duplicate their domain runtime.

## 1. Research question

A binary viable/non-viable label hides how much operational flexibility remains. Two information states may both be viable while one has many distinct, affordable recovery continuations and the other has exactly one brittle continuation.

This specification adds a measurement layer to the exact viability and decentralized-viability work:

> How much distinct, admissible, affordable and executable future capability remains, and how quickly does that capability disappear as information, resources, deadlines, topology or coordination conditions deteriorate?

The object of study is not the number of graph paths. It is the set of continuation policies that the declared controller class can actually execute under the declared information and authority constraints.

## 2. Formal objects

Let an operational information state at time t be z_t. It includes only information available to the relevant controller: current belief/information set, delivered messages, public resource ledgers, current time/deadlines and valid authority state. Hidden physical state and evaluator-only labels are excluded.

For a finite-horizon game G and controller class Pi, define:

- V_t(z): true iff there exists a policy in Pi that preserves all declared admissibility constraints for every admitted disturbance through the horizon.
- A_t(z): the set of admissible first decisions for which at least one policy continuation in Pi remains viable.
- P_t(z): the set of viable continuation policy trees rooted at z, with policy equivalence defined below.
- R_t(z, q, d): the set of viable policies that reach target capability envelope q within deadline d while preserving intermediate admissibility.

For decentralized controllers, Pi must be implementable from each agent's local observation/action history and messages actually delivered before the decision deadline. The centralized controller class is a separately labelled information-rich upper bound. A centralized policy is not a decentralized witness.

### Policy equivalence

Do not count syntactically different policy trees as different options when they induce the same observable action and message behavior on every admitted history. Canonicalize policy trees by their history-to-decision mapping over the finite admitted game. Preserve distinctions that alter any of:
- first action or intervention;
- sensing/request choice;
- recipient, payload class or message timing;
- successor-observation contingent decision;
- authority/lease requirement;
- resource debit or recovery outcome.

On tiny exact games, enumerate canonical policy trees and compare them with an independent history-tree reference. On larger approximate systems, report lower/upper bounds or a clearly labelled sampled diversity estimate; never present a sampled count as an exact option count.

## 3. Measures (keep dimensions separate)

### 3.1 Viable-action breadth

Report |A_t(z)| and the identities of all actions with exact continuation witnesses. Also report the number of distinct successor observation branches each action must handle. This is a local branching diagnostic, not a complete measure of future flexibility.

### 3.2 Continuation-option breadth

Report the number of canonical viable policy-tree equivalence classes |P_t(z)| on admitted tiny games. Publish the policy equivalence rule, horizon and cap. If enumeration reaches a cap, return a lower bound plus capped/unknown; never return the partial count as exact.

### 3.3 Recovery-option diversity

Partition R_t(z,q,d) by recovery mechanism class (e.g. reroute, repair, reserve activation, load shedding, alternate supplier, controlled shutdown/restart). The domain supplies the class mapping before evaluation. Report:
- number of represented mechanism classes;
- minimum cost and minimum time per class;
- whether classes are genuinely independent or share a declared common dependency;
- the fraction of classes surviving each ablation/disturbance family.

Do not infer independence from different action names or graph paths.

### 3.4 Future-option retention

For a fixed declared initial information-state distribution mu and matched budget/horizon, compare the post-decision continuation set with the pre-decision set.

For a selected first decision a and delivered public successor observation y, define Desc_y(P_t(z), a) as the set of canonical continuation subtrees induced by viable policies in P_t(z) that choose a at the root and specify a continuation for y. Canonicalize these subtrees using the same history-to-decision equivalence rule used for P. Let P_{t+1}(z_y) be the post-decision viable continuation set under the actual public successor information state.

Then report:

- retained_y = Desc_y(P_t(z), a) intersect P_{t+1}(z_y);
- newly_enabled_y = P_{t+1}(z_y) minus Desc_y(P_t(z), a);
- lost_y = Desc_y(P_t(z), a) minus P_{t+1}(z_y);
- FOR_t(a,y) = |retained_y| / |Desc_y(P_t(z), a)|.

The numerator and denominator now inhabit the same canonical continuation-policy universe. If the denominator is zero or the cross-state canonical mapping is undefined, report not_applicable/unknown, not zero. Publish the mapping algorithm and prove it preserves the declared policy-equivalence relation on tiny fixtures.

Report the responsible observation/message event, resource debit and deadline for every set change. New information may enable options, while the action cost or delay may remove others; do not attribute both effects to information alone.

Do not compare raw counts across different games or different policy classes. Aggregate only under a frozen common distribution and report per-family results.

### 3.5 Viability margin as a vector

Do not collapse heterogeneous margins into an arbitrary scalar. For each information state, calculate the largest separately admissible degradation along each declared axis while viability remains true:

- resource margin: additional debit or reserve reduction tolerated;
- deadline margin: maximum delay tolerated before the recovery deadline;
- observation margin: additional ambiguity / observation aliasing tolerated;
- communication margin: maximum delivery delay, loss or bandwidth reduction tolerated;
- disturbance margin: largest admitted disturbance-set expansion under a specified nested expansion operator;
- topology margin: number/cost of additional edge/node failures tolerated under a specified failure-set ordering;
- authority margin: remaining lease/authorization validity before action becomes inadmissible;
- model margin: distance to the nearest declared support/assumption boundary, only where a defensible metric exists.

Every axis needs a monotone perturbation operator and a frozen search procedure. If monotonicity does not hold, report the full response curve or Pareto surface instead of a single margin. Unknown is not zero. Different units must not be summed.

### 3.6 Capability depletion ledger ("viability debt")

A productive action can preserve current service while consuming options that are expensive or impossible to restore. Examples include spending protected-but-reallocatable reserves, removing a redundant route, increasing dependence on one communication path, burning a repair window, or allowing a required authority lease to expire.

Record this as a **capability-depletion ledger**, with "viability debt" as an optional domain-facing name. It is not a universal scalar score.

For each committed action and realized public successor, record:
- canonical continuation-policy classes lost, retained and newly enabled;
- recovery mechanism classes lost, newly enabled or temporarily blocked;
- resource/reserve debit and the protected terminal reserve remaining;
- change in each independently defined viability-margin axis;
- new single points of failure or increased common-cause dependence;
- deadline slack and information/communication dependencies consumed;
- whether each lost option is reversible, conditionally recoverable, permanently lost or unknown;
- the least-cost / least-time restoration action and evidence, when one is known.

The ledger must be event-sourced and preserve the set identities or canonical witnesses that justify each change. Do not sum per-tick option-loss counts: the same option could be counted repeatedly, restored and lost again, or represented under a new but equivalent policy tree. Reconcile against canonical continuation classes before reporting cumulative depletion.

If a dashboard needs a scalar "debt" index, it must be a separately declared domain policy projection with explicit weights, units, horizon and stakeholder acceptance. Always display the underlying vector and uncertainty beside it. An unweighted sum across policy counts, money, seconds, capacity and authority validity is invalid.

### 3.6 Option-loss lead time and distinct exit estimands

Keep three clocks distinct:

1. **TTEV (trajectory time-to-exit-viability):** the first realized time at which the trajectory leaves the declared survivability/constraint set. Preserve the literature's meaning; Ivanov (2026) defines TTEV as the first time the realized trajectory violates a survivability constraint.
2. **TTPE (time-to-policy-exhaustion):** the first decision time at which the current information/resource/authority state has no admissible continuation policy in the declared controller class and finite horizon. This is our proposed distinct estimand. It can occur while current physical service remains within its constraint set.
3. **Service-failure time:** the first realized service-level violation under the domain's explicit service predicate.

Also measure the first time recovery-option diversity falls below a preregistered minimum and the disappearance of the final independent recovery mechanism. These are leading indicators, not synonyms for any of the three clocks.

Report event ordering, censoring and lead-time distributions. TTPE is horizon- and controller-class-relative; always publish both. A loss-of-option warning is useful only if it precedes the relevant failure with enough actionable lead time. Do not call an option count a warning if the controller cannot act on it.

## 4. Information and coordination value

For a sensing or communication request m, compute the change in the viable continuation set under each delivered public outcome y:

DeltaP(m,y) = P(z_y) - P(z_before)

Report separately:
- options newly enabled;
- options removed by resource/latency costs;
- options preserved by timely delivery;
- outcome branches in which the message is lost, late, stale or invalid;
- message and sensing resource costs;
- whether the request changes the viable first-action set A, not merely belief entropy.

A request is decision-relevant only if at least one admitted outcome changes a declared feasible action, viable continuation, recovery deadline or safety disposition. Information that reduces entropy without changing any of these is not assigned positive viability value.

The value-of-information comparison must include the complete lifecycle cost: sensing, transmission, retries, wakeups, compute, synchronization delay, authority checks and the opportunity cost of consuming recovery reserves.

## 5. Exact v0.1 benchmark protocol

Start with finite deterministic/adversarial games only. Probability-weighted and stochastic variants require separate versions and calibrated models.

### Required paired game families

1. Same service and same binary viability, but different viable-action breadth.
2. Same viable-action breadth, but different continuation-option breadth.
3. Several syntactically distinct paths that share one common failure dependency; do not overcount recovery diversity.
4. Multiple genuinely independent recovery mechanisms with matched service and cost.
5. A cheap sensing request that separates states before the last safe decision.
6. A high-entropy observation that changes no viable action.
7. A low-entropy observation that restores a critical recovery option.
8. A message that arrives after the commitment deadline.
9. A stale message that was valid when sent but invalid at receipt.
10. Communication that restores one option but consumes the only repair reserve.
11. A topology with high current flow but zero viable continuation.
12. A temporarily degraded topology with multiple affordable recoveries.
13. Two decentralized agents whose local actions are individually feasible but jointly incompatible.
14. A centralized viable state that is not decentralized viable without a timely information request.
15. A model-support boundary where an approximate method must abstain.
16. A disturbance-set expansion that removes the last recovery option before service falls.
17. An authority lease expiry that invalidates an otherwise physically feasible action.
18. Permutation, hidden-label and evaluator-noninterference controls.

### Required baseline arms

- current max-flow/min-cut and structural graph metrics;
- greedy immediate-service restoration;
- minimum-cost repair and reserve-route heuristics;
- exact #14290 memoryless observation-policy oracle;
- exact #14318 belief/history-conditioned oracle when implemented;
- centralized full-information DP (upper bound only);
- decentralized no-communication policy;
- periodic synchronization;
- threshold/event-triggered communication;
- ask-type decision-focused communication;
- finite-horizon MPC / robust MILP where the model can be matched;
- clairvoyant disturbance-aware policy (upper bound only).

All arms must share the same action set, disturbance support, observation rights, deadline, resource vector and terminal reserve. Report solver wall time and compute limits. Do not compare methods under different information or resource budgets.

## 6. Required reporting vector

Every benchmark run reports, without hiding trade-offs:
- service delivered, service deficit area and worst-group service;
- exact binary viability and exact false-viable/false-unviable counts on reference games;
- viable-action breadth and witness identities;
- exact or bounded continuation-option breadth;
- recovery mechanism diversity and shared dependencies;
- minimum recovery time, cost and deadline slack;
- viability-margin vector and perturbation definitions;
- TTEV (constraint-set exit), TTPE (policy exhaustion), option-loss lead time and physical service-failure time;
- sensing and communication cost, bytes, delivery latency, loss, retry and staleness;
- resource vector including protected terminal reserve;
- policy abstention, unsupported/capped/unknown dispositions;
- decision regret and matched-cost Pareto frontiers;
- per-family, per-seed and held-out graph-family results.

Never replace unknown, capped, censored or unmeasured values with zero. Keep exact adversarial labels separate from probabilistic estimates.

## 7. Industry and state-of-the-art comparison

The synthetic exact game is a correctness instrument, not an industrial benchmark by itself. Comparison must proceed through matched model classes and named domain adapters.

### Research baselines

- **Belief-space safety:** reproduce the layered goal/information/safety separation in Vahs, Verhagen and Tumova (2026), including BCLF/BCBF-style information and safety contracts where the model assumptions can be matched. Compare safety, task completion, information cost and runtime separately.
- **Selective certification:** reproduce the DEPLOY-RL estimand and its Deploy/No-Deploy/Abstain contract before comparing false-go values. Its published false-go/coverage values are protocol-specific and are not interchangeable with an adversarial exact false-viable label or a 10^-4 risk target.
- **Ask-type coordination:** reproduce Trombetta et al. (2026) where the protocol and implementation are available. Match message cost, delivery delay, local information, task objective and communication opportunities. A simplified heuristic must be labelled an adaptation, not a reproduction.
- **Dec-POMDP planning:** use the MADP Toolbox and its supported discrete multi-agent decision-process algorithms as a comparator family on matched finite Dec-POMDP instances. Preserve exact small-instance brute-force/JESP-style references where feasible. Do not compare our robust adversarial game directly with a stochastic Dec-POMDP without publishing the model conversion and objective differences.
- **Operations research:** compare exact DP with robust MILP / mixed-integer formulations on instances where the state, action, disturbance and information constraints can be represented equivalently. Report solver, version, hardware, optimality gap, time limit and feasibility status. Commercial solvers are strong baselines, not strawmen.

### Exact ask-type reproduction suite

The IEEE RA-L 2026 ask-type paper provides a concrete reproduction target. It is not a generic one-way-message baseline: it defines an agent-centric **broadcast-query** protocol over local action-observation histories (AOHs).

Each agent maintains its own local AOH and a probability-weighted set of possible joint AOHs / joint beliefs consistent with that local history. At each step it:

1. Computes the locally selected joint action and expected return without communication (\(a^i_{t,NC}\), \(V^i_{t,NC}\)) using the distribution over possible joint beliefs and a Q-POMDP one-step lookahead heuristic.
2. Computes \(V^i_{t,C}\), the expected value estimate if it had all agents' observations, using the maximum Q value for each possible joint AOH.
3. Requests the other agents' AOHs since the last common communication point when \(|V^i_{t,C}-V^i_{t,NC}| \ge C_{comm}\).
4. On request, reconstructs the joint AOH and belief, then follows the fixed centralized policy.
5. Responds to outstanding requests with its own local AOH since the request time.

The paper uses a shared centralized policy computed offline with SARSOP. The communication model assumes availability, instantaneous delivery and reliability; communication is costly. Its request is broadcast to the other agents. When not communicating, an agent may use local information, so agents can temporarily choose inconsistent joint actions. This differs materially from PR #14391's current deterministic outgoing-message catalogue, which is a narrow exact one-decision reference and not a paper reproduction.

The exact Q-POMDP expression and trigger must be reproduced, not replaced with entropy or generic EVSI. The paper's trigger is an absolute value difference against communication cost; preserve that published rule in the baseline and investigate alternatives only in separate arms.

Its four reported Dec-POMDP benchmarks are:

| Benchmark | Agents | State count | Joint action count | Joint observation count | Horizon | MC runs | \(C_{comm}\) sweep |
|---|---:|---:|---:|---:|---:|---:|---|
| Multi-Agent Tiger | 2 | 2 | 9 | 4 | 6 | 100 | 0.0, 0.8, 2.0, 10.0 |
| Meeting in a Grid 2×2 | 2 | 16 | 25 | 16 | 5 | 15 | 0.0, 0.2, 0.4, 0.8 |
| Mars Rovers | 2 | 256 | 36 | 64 | 15 | 15 | 0.0, 0.2, 2.5, 10.0 |
| Warehouse | 2 | 100 | 25 | 256 | 15 | 50 | 0.0, 0.4, 1.0, 5.0 |

The Warehouse case is a two-agent 3×4 obstacle grid with a common rendezvous target and local boundary observations (blocked/unblocked cardinal directions). Its obstacle layout creates bottlenecks and alternative routes, requiring route and timing coordination.

### Required reproduced baselines and metrics

Compare:
- **ACOM:** always communicate / MPOMDP execution;
- **APJC:** implementation with the logic of ACE-PJB-Comm;
- **OURS:** the paper's ask-type algorithm;
- the fixed offline centralized SARSOP policy used by all runtime methods.

Report the paper's exact metrics:
- mean cumulative reward with 95% confidence intervals;
- communication frequency \(f_c\) (%);
- average decision-computation time per run;
- maximum dimension of the estimated joint-AOH/belief set, averaged over runs;
- action-inconsistency frequency \(f_{a\ne}\) (%), i.e. frequency at which agents locally select different optimal joint actions.

The paper uses POMDPs.jl utilities and explicitly calls its implementation demonstrative and non-optimized; its reported runtime is illustrative and is not a hardware-independent speed benchmark. Reproduce the baseline stack for fidelity, record its versions and hardware, and keep production Rust implementation performance evaluation separate.

The paper reports the following communication cost sweeps (not one universal sweep): Tiger 0.0/0.8/2.0/10.0; Meeting 0.0/0.2/0.4/0.8; Mars 0.0/0.2/2.5/10.0; Warehouse 0.0/0.4/1.0/5.0. Preserve each task's exact reward, transition, observation, initial belief, horizon, discount, cost and seed definitions. Do not reconstruct benchmark semantics from names alone. Archive exact source files, versions, provenance and digests. Where an original benchmark or APJC implementation cannot be obtained, publish a clearly labelled adaptation rather than calling it a reproduction.

### Probability-pruning caveat: critical adversarial control

To control belief-set growth, the paper prunes joint-history probabilities below \(10^{-4}\). The authors state that this threshold is empirical, sensitive and may need domain-specific tuning. This is a stochastic approximation choice, not a worst-case guarantee.

Required work:
- reproduce the \(10^{-4}\) setting exactly in the paper-faithful lane;
- measure sensitivity to preregistered thresholds and no-pruning cases where tractable;
- record discarded branch count and probability mass per step and cumulatively;
- create a negative control where the only viability-destroying branch has probability below \(10^{-4}\);
- preserve every admitted disturbance in the exact adversarial lane regardless of nominal probability or rarity.

The authors also identify the optimistic local-information assumption as potentially problematic in high-risk settings when communication is expensive, and the VOI trigger is myopic: future benefits from an immediate communication cost can be missed. These are direct falsification opportunities for our future-option-aware trigger.

### Beyond the published assumptions

Only after reproducing the original stochastic results, add a separately labelled robust stress-test matrix:
- delayed broadcast request and delayed individual reply;
- packet loss, duplication, reordering and stale AOH;
- asymmetric bandwidth and message costs;
- shared/common-cause communication outage;
- request storm and duplicate suppression;
- agent churn and membership change;
- deadline expiry before response;
- private/local belief divergence and action inconsistency;
- low-probability catastrophic branch;
- exhausted communication budget versus protected recovery reserve.

For these variants, preserve explicit request, send, receipt, response, delivery, expiry and resource ledgers. Do not silently change the publication's instantaneous/reliable communication model.

### TOPO-ADAPT robust viability extension

On the same small transition supports, add a separate adversarial lane:
- exact centralized viability;
- exact decentralized history/policy-tree viability;
- robust viability of the frozen ask-type policy;
- TTPE (policy exhaustion) and trajectory TTEV as separate event clocks;
- false-viable outputs and selective coverage;
- future-option retention and recovery-deadline success;
- complete communication, sensing, compute, action and protected-reserve accounting.

A paper-faithful stochastic run is not a robust guarantee. Keep expected reward, probabilistic and adversarial result namespaces separate.

Primary source: Trombetta, Capello, Shell and Rossi (2026), IEEE Robotics and Automation Letters 11(8), 9144–9150, DOI https://doi.org/10.1109/LRA.2026.3703246. Its open-access article is used as a reproduction target, not as new TOPO-ADAPT results.

### Viability-theory prior-art boundary

Ivanov (2026), *Analytical and agent-based extensions of supply chain viability modeling in intertwined supply networks*, already connects viability kernels, structural dynamics and decentralized multi-agent coordination, and introduces trajectory TTEV. It explicitly distinguishes theoretical viability from operational viability under non-coordinated agent decisions. Its own conclusion identifies small-scale illustrative examples and one-dimensional inventory viability thresholds as limitations and calls for larger industry-driven MAS models. Our novelty claim must therefore concern the exact, bounded graph-control contract and independently checked observation/message/resource semantics, not decentralized viability or TTEV in general.

Ivanov's 2026 review, *Supply chain viability: Foundations, perspectives, and future research agenda*, further emphasizes prolonged systemic shocks, engineered variety, capability-centric viability and digital twins. These reinforce the need for held-out systemic-shock families and domain adapters, but do not validate our proposed metrics.

### Industrial transfer: water distribution as a first candidate

Use established water-network benchmark models rather than inventing a synthetic-to-real mapping:
- University of Exeter Centre for Water Systems benchmark library, including operation and design/resilience cases and EPANET input files: https://www.exeter.ac.uk/research/centres/cws/resources/benchmarks/
- The Exeter library includes useful operational cases such as Richmond, plus design/resilience cases such as D-Town and Anytown. Select by task; do not treat a skeletonized Richmond topology as an equivalent hydraulic model.
- The 2025 EPANET benchmark-library technical note compiles 44 problems and classifies them by topology and operational features: https://doi.org/10.1590/2318-0331.302520240134
- Use the U.S. EPA's official EPANET 2.2 engine / toolkit as the hydraulic reference implementation: https://www.epa.gov/water-research/epanet and https://github.com/USEPA/EPANET2.2
- BWSN, C-Town and Anytown benchmark families where the published model and scenario contracts are available.
- DHALSIM as a cyber-physical co-simulation comparator for hydraulic process simulation plus network/host emulation, where its implementation and benchmark configuration can be reproduced: https://doi.org/10.1061/JWRMD5.WRENG-5853

The adapter must preserve hydraulic feasibility and service semantics (pressure, flow, storage, pump/valve limits, water quality where modelled), while explicitly modelling telemetry age, communication loss/delay, controller authority and action execution. A max-flow graph abstraction is not a hydraulic model. First establish the simulator's baseline outputs against its reference cases; only then compare viability policies.

### Industrial assurance boundary

IEC 61508 and sector-specific IEC 62061 establish functional-safety lifecycle requirements for safety-related control systems; they are not benchmark algorithms and cannot be replaced by a viability score or a research certificate. The current IEC 62061 consolidated edition is IEC 62061:2021+AMD1:2024+AMD2:2026 (Edition 2.2; Amendment 2 published 20 March 2026): https://webstore.iec.ch/en/publication/112847. Its machinery-specific scope must not be generalized to water infrastructure or all distributed networks. Use them as a lifecycle/assurance mapping: hazard and safety-function definition, requirements traceability, verification, validation, modification control and operational evidence. The current specification supports research evidence generation only and does not claim compliance or certification.

### Fair comparison contract

Every published comparison must disclose:
- identical model, initial conditions, disturbance support and service constraints;
- identical observation rights, communication assumptions and action authority;
- complete lifecycle resource accounting, including sensing, messages, compute, actuation and reserve;
- hardware, software versions, solver configuration, runtime and optimality gap;
- exact/adversarial versus stochastic/probabilistic assumptions;
- train/calibration/test separation and graph-family holdouts;
- full service–viability–recovery–cost Pareto frontiers, not one composite score;
- failure cases, unsupported states, abstentions and censored runs.

The defensible competitive claim is not "better than industry" in general. It is a specific measured advantage on a matched task and contract, with exact correctness on the admitted reference games and independent domain validation.

## 8. Hypotheses and falsifiers

- H1 — option breadth adds predictive information: among states with equal current service and equal binary viability, continuation-option/recovery diversity predicts robustness to subsequent admissible perturbations.
- H2 — option margins and capability depletion provide earlier warning: at least one margin axis or depletion-ledger event identifies impending loss of recoverability earlier than current service metrics, with actionable lead time.
- H3 — decision-focused information preserves options: at matched full resource cost, targeted sensing/asking preserves more viable continuation classes than periodic or entropy-greedy information acquisition.
- H4 — decentralized option accounting exposes hidden infeasibility: local-action compatibility and delivered-message constraints explain a measurable portion of the centralized/decentralized gap.
- H0 — no incremental value: option-breadth and margin measures add no predictive or decision value over existing viability, recoverability, service and resource measures under held-out graph families.

A hypothesis is not supported by correlation on the same fixtures used to define the measure. Use held-out graph generators, disturbance families and preregistered thresholds.

## 9. Promotion gates (prospective, not achieved)

1. Exact canonical policy-tree enumeration agrees 100% with an independently written history-tree reference on all admitted tiny games.
2. Policy-equivalence canonicalization is permutation invariant and mutation tested.
3. No hidden state, future disturbance, undelivered message or evaluator label reaches a candidate policy.
4. Every message/sensing event has send/acquisition, delivery, expiry, resource and provenance accounting.
5. Capped enumeration returns explicit capped/unknown, never an exact partial count.
6. Viability-margin perturbation operators are documented and independently tested for monotonicity; non-monotone axes use response curves.
7. Option-loss warning lead time is evaluated against physical service failure on frozen positive and negative controls.
8. All comparisons are paired at matched information, compute and complete resource cost.
9. Any claimed improvement is reproduced on at least three held-out graph families with confidence intervals and preregistered effect criteria.
10. No SOTA or industrial-safety claim follows from synthetic benchmark performance alone.

## 10. Execution order

1. Keep #14290 and #14346 as exact correctness work; do not add option metrics to their recurrence.
2. Implement #14318's exact belief/history information-state oracle and independent history-tree reference.
3. Extend #14349's centralized/decentralized policy-tree comparison, delivered-message semantics and separate trajectory-TTEV / policy-exhaustion-TTPE clocks; #14391 is the bounded one-decision starting fixture, not the multi-step endpoint.
4. Add this specification's exact canonical continuation-option enumeration only for tiny games, behind explicit state/policy caps.
5. Add the 18 paired fixtures and negative controls, including shared-risk/common-cause and message-deadline controls.
6. Add matched ask-type, periodic, event-triggered, entropy and decision-focused sensing/communication baselines; reproduce the published stochastic Dec-POMDP lane separately.
7. Freeze graph-family splits, benchmark manifests, baseline versions and metric estimands before approximate learning.
8. Develop sound regional/interface composition under #14394 before claiming scale-out from local kernels; reuse SE-RTA and the assumption-bound certificate-lease contract rather than creating new authority or lease systems.
9. Transfer the metric contract to a hydraulic/utility domain only after a named physical model, simulator reference outputs, operational evidence and independent validation are available.

The future-option metrics are an evaluation layer over the viability and decentralized-policy references, not a replacement for their mathematical semantics. Regional compositional soundness is a separate scale-out problem owned by #14394.

## 11. Claim boundary

This document is a research specification. It contains no implementation, compiled code, executed tests, empirical result, calibrated probability, physical validation or industrial qualification. It does not establish superiority over published methods. Its purpose is to make future-option preservation measurable and falsifiable while composing with the existing exact, belief-state and decentralized work rather than duplicating them.
