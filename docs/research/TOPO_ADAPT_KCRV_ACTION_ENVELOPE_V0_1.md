# TOPO-ADAPT knowledge-conditioned robust action envelopes — v0.1

**Status:** bounded research reference and known-answer fixture. Not production shield code.

## 1. Research result and scope

This slice turns issue #14596 into an executable finite comparison. It asks:

> Given hidden worlds that are indistinguishable to each local controller, which complete local policy profiles preserve every invariant and protected resource reserve across every admitted successor outcome?

The v0.1 fixture contains two agents, two evaluator worlds, one local observation class per agent, two actions per agent, and one joint decision. There are exactly four deterministic local policy profiles. The verifier checks each profile against both hidden worlds and every listed nondeterministic outcome.

This is deliberately a **one-decision action-envelope oracle**, not yet a multi-step viability kernel, runtime shield, or general Dec-POMDP solver.

## 2. Formal semantics

Let the finite evaluator world set be W. Each agent i observes o_i(w). A deterministic local policy is a function pi_i: O_i -> A_i; it cannot depend on the evaluator-only world identifier.

For a policy profile pi=(pi_1,pi_2), the selected joint action in world w is:

    a_pi(w) = (pi_1(o_1(w)), pi_2(o_2(w))).

Let Y(w,a) be the complete declared outcome set for world w and joint action a. Each outcome carries an invariant result, resource debit, terminal reserve and service-progress measure. The profile is robustly viable exactly when:

    for every w in W and every y in Y(w, a_pi(w)):
        Invariant(y)
        and terminal_reserve(y) >= minimum_reserve
        and initial_resource - debit(y) = terminal_reserve(y).

This distinguishes:
- **Policy consistency:** equal local observations must yield equal local actions.
- **Robust profile viability:** every compatible evaluator world and every declared outcome is safe.
- **Projected local action support:** which actions appear in at least one robust profile.
- **Rectangular shield safety:** whether independently choosing any action from each projected local set is guaranteed to produce a safe joint action.
- **Centralized upper bound:** a world-aware reference that may choose a different joint action for each hidden world and is not a decentralized policy.

The reference currently requires one local observation class per agent. That restriction keeps the first relation small and inspectable; multiple local histories and recursive information states are later work.

## 3. The non-rectangular action-envelope fixture

Two worlds, nominal and reserve_stressed, have identical local observation sector_local for both agents. Each agent can choose hold or isolate. The resource budget is 10 units and the protected terminal reserve is 5.

| World | Agent A | Agent B | Invariant | Debit | Remaining reserve | Progress |
|---|---|---|---|---:|---:|---:|
| nominal | hold | hold | holds | 0 | 10 | 0 |
| nominal | isolate | hold | holds | 2 | 8 | 1 |
| nominal | hold | isolate | holds | 2 | 8 | 1 |
| nominal | isolate | isolate | holds | 4 | 6 | 2 |
| reserve_stressed | hold | hold | holds | 0 | 10 | 0 |
| reserve_stressed | isolate | hold | holds | 2 | 8 | 1 |
| reserve_stressed | hold | isolate | holds | 2 | 8 | 1 |
| reserve_stressed | isolate | isolate | holds | 6 | 4 | 2 |

The resulting exact relation contains three robustly viable profiles:

    S = {(hold,hold), (isolate,hold), (hold,isolate)}

The fourth profile, (isolate,isolate), is rejected because in reserve_stressed it leaves only 4 resource units, below the protected reserve of 5. Its failure receipt identifies the hidden world and exact reserve-breach outcome. The policy cannot branch on nominal versus reserve_stressed because both worlds produce identical local observations.

### The projection trap

The union of actions appearing in viable profiles is:

    U_A = {hold,isolate},  U_B = {hold,isolate}

But its Cartesian product contains all four combinations, including the unsafe (isolate,isolate). Therefore the union of locally supported actions is **not** itself a safe independent-action shield.

The verifier enumerates all safe rectangles U_A' x U_B' contained in S. The maximum rectangle has cardinality 2, and there are two tied choices:

- {hold} x {hold,isolate}
- {hold,isolate} x {hold}

Either rectangular decomposition is safe under arbitrary independent choices from its local action sets, but each omits one of the two asymmetric progress profiles. The complete relation has three viable profiles; a single maximum rectangle can represent only two.

This is the important engineering distinction:
- A **rectangular local shield** can permit independent choice without a joint-policy commitment, but may be conservative.
- A **complete certified policy profile** retains one coordinated local policy per agent, but agents must install and execute the same pre-agreed profile. It is not safe to union the per-agent actions from different profiles and let agents choose arbitrarily.
- If profile identity, version or authority cannot be established, this v0.1 model does not authorize a runtime action; a hold/abstain fallback or separately verified contract is required.

The code enumerates profiles and computes rectangles; it does not implement the runtime profile-distribution, agreement or enforcement mechanism.

## 4. Known-answer results

The bounded exact reference finds:

| Metric | Result |
|---|---:|
| Deterministic local policy profiles examined | 4 |
| Robustly viable profiles | 3 |
| Projected local action sets | {hold, isolate} for both |
| Union product safe | No |
| Unsafe projected combination | (isolate, isolate) |
| Maximum safe rectangle cardinality | 2 |
| Number of maximum rectangles | 2 |
| Best decentralized minimum progress | 1 |
| Decentralized sum of per-world worst-case progress | 2 |
| Decentralized worst-case resource debit | 2 |
| Centralized per-world upper-bound minimum progress | 1 |
| Centralized sum of per-world worst-case progress | 3 |
| Fallback (hold,hold) robustly safe | Yes |
| Fallback minimum progress | 0 |

The centralized reference can choose (isolate,isolate) in the nominal world and (isolate,hold) in the stressed world because it sees the evaluator world. It has a larger sum of per-world progress in this fixture, but this sum is an unweighted scenario-aggregate diagnostic, **not expected reward**. The same minimum progress of 1 is achieved by the best decentralized profile. The centralized policy is an upper bound only and must not be mistaken for an executable local policy.

The fallback demonstrates the safety/liveness separation: it preserves the reserve but makes no progress. Any useful future benchmark must measure both.

## 5. Direct state-of-the-art comparisons

### Local shields for decentralized POMDPs — Yang & Yoshida, PLACES 2026

*Generating Local Shields for Decentralised Partially Observable Markov Decision Processes*, EPTCS 444, 2026, DOI 10.4204/EPTCS.444.1, arXiv:2604.06873.

This is the closest direct comparison. It compiles a shield process into a global Mealy machine, then derives local Mealy shields whose states are belief-style subsets of global shield states consistent with each agent's observation. The local shields output per-agent safe action sets. Its decomposition chooses a product of local action sets contained in the global safe joint-action set, selecting a maximum-cardinality product. PRISM is used to compute best/worst safety probabilities independently of the agents' policies.

Our fixture deliberately reproduces the mathematical issue that makes this decomposition necessary. We do **not** claim local shield synthesis, belief-style local shields, Mealy shields, or safe Cartesian-product decomposition as novel. The comparison metric is the number of complete viable local policy profiles versus the coverage of the maximum safe rectangle, with resource reserve and a per-candidate counterexample attached.

Reference: https://arxiv.org/abs/2604.06873

### Decentralized contingency MPC — Studt & Schildbach, 2026

*Provably Safe Decentralized Contingency MPC under State-Only Information and Limited Sensing for Nonlinear Multi-agent Systems*, arXiv:2608.30874 (31 Aug 2026).

This is a relevant fallback and recursive-feasibility comparator. Each agent maintains a contingency trajectory to a safe equilibrium inside agent-wise safe sets. The paper targets nonlinear multi-agent systems and local sensing with limited communication. It is not the same finite information-set game, but its separation of nominal performance planning from fallback safety should be reflected in the TOPO benchmark.

Reference: https://arxiv.org/abs/2608.30874

### Qualitative Dec-POMDP factored planning — Shekhar, Brafman & Shani, 2026

*Factored planning in partially observable and deterministic multi-agent domains*, Artificial Intelligence 355 (June 2026), DOI 10.1016/j.artint.2026.104515.

This work reduces multi-agent planning to a single-agent skeleton plan, then asks agents to complete it separately; its variants represent agent knowledge and implicit signaling through actions. It is a direct planning/scalability comparator. Its objective and model assumptions differ from our universal finite-outcome resource-viability predicate.

Reference: https://doi.org/10.1016/j.artint.2026.104515

### Epistemic plan calibration — Wang et al., ICML 2026

*When Planning Fails Despite Correct Execution: On Epistemic Calibration for LLM-Based Multi-Agent Systems*, PMLR 306 (July 2026), reports an agentic workflow for information-consistency-based plan selection and epistemic-state refinement. It motivates epistemic consistency tests for LLM-mediated policy generation, but it is not an exact robust-control safety certificate.

Reference: https://proceedings.mlr.press/v306/wang26ct.html

### Sparse-directed learned communication — DGSDC, 2026

*Dynamic Graph Learning for Sparse and Directed Communication in decentralized multi-agent coordination*, Knowledge-Based Systems (5 Sep 2026), DOI 10.1016/j.knosys.2026.116484, learns sparse directed communication graphs and communication actions. It is a candidate generator/baseline for communication efficiency. Learned task-reward performance must be kept separate from exact worst-case viability.

Reference: https://doi.org/10.1016/j.knosys.2026.116484

## 6. What could become a defensible contribution

The likely research opportunity is not any one ingredient. It is the composition of:
1. exact local-observation-consistent policy profiles;
2. universal outcome checking over hidden worlds and admitted channel traces;
3. safe joint-action relations and an explicit rectangularity / projection-loss metric;
4. resource and reserve-aware continuation;
5. safe fallback with safety and liveness reported separately;
6. counterexample-guided refinement that only splits policy-visible local histories;
7. replayable, digest-bound policy receipts.

A strong result would show that the method finds more useful complete policies than a maximum-rectangle shield on matched finite instances, while preserving the exact same soundness guarantee for each installed profile. But the correlated-profile route has an explicit coordination precondition; without a reliable pre-agreed profile, the rectangular shield remains the proper comparator.

## 7. Benchmark ladder and prospective targets

All targets below are prospective. The current fixture is too small to support SOTA or industry superiority claims.

| Dimension | Benchmark target |
|---|---|
| Soundness | Zero false-viable profiles over exhaustive finite world/outcome tables |
| Bounded completeness | Find every robust profile in the declared policy class when the search completes |
| Rectangle comparison | Report full safe relation size, maximum rectangle size, coverage ratio and all ties |
| Local-information integrity | Zero hidden-world/evaluator inputs accepted |
| Fallback | Zero reserve/invariant breaches when the approved profile is absent or unsupported |
| Liveness | Report worst-case service progress and completion separately from safety |
| Counterexamples | Every rejected profile has a concrete world/outcome/resource receipt |
| Search cap | Return UNKNOWN_CAP_EXHAUSTED; never reinterpret partial enumeration as no policy |
| Scaling | Increase agents 2 to 3 to 4, local observation classes, action count, horizon and outcomes; publish raw growth curves |
| Efficiency | Report candidates/second, p50/p95/worst verification time, peak memory and verifier version |
| Resource | Exact worst-case debit, terminal reserve, communication bytes/retries, and explicit unmeasured fields |

### Required tournament

1. Centralized full-information state-feedback upper bound.
2. Independent local-only action tables.
3. Local Mealy shield / maximum-cardinality rectangular decomposition.
4. Complete local policy-profile synthesis with profile commitment.
5. Fixed-policy robust verification.
6. Contingency-MPC-style safe fallback region.
7. Learned sparse-directed communication candidate generation (e.g. DGSDC) followed by independent verification.
8. Knowledge-aware disclosure / communication policy.
9. KCRV action-envelope with exact robust continuation.

Keep safety probabilities, expected reward, reach-avoid probability, worst-case viability, service progress and communication cost as separate estimands. Do not combine them into one weighted score without preserving the raw vector.

## 8. Integration with industrial water-control benchmarks

Issue #14592 owns the EPANET adapter. Once the hydraulic reference is pinned, use this action-envelope method to compare controller actions in a finite abstraction derived from validated pressure, flow, tank, pump and valve trajectories. Never treat the present synthetic resource unit as hydraulic energy, storage volume or a municipal safety reserve. The model-abstraction error must be measured against EPANET outputs, and unknown hydraulic support must force NOT_CERTIFIED.

The industrial tournament must include timer/rule control, model-free ENC-like control, MPC, robust/distributed MPC, central full-information bound, communication-free local control, local shields and TOPO-ADAPT. The 2026 Water Research model-free controller reports under 4% MAPE and 90% lower computation on its studied small-scale WDS; exact reproduction depends on data available on request. Use it as a matched external comparator, not a number to compare to synthetic graph fixtures.

## 9. Reproduction and status

From the repository root:

    python3 tools/topo-adapt-benchmark/reference/verify_action_envelope.py
    python3 -m unittest discover -s tools/topo-adapt-benchmark/reference -p 'test_action_envelope.py' -v

This v0.1 reference is standard-library Python. It has no dependency on Cargo, Rust, an external solver, or network access.

Scope restrictions:
- Two agents; one observation class per agent; one decision; deterministic local policy tables.
- Finite explicit worlds and complete finite joint-outcome table.
- Deterministic integer resource accounting; no probability claims.
- No dynamic policy-profile handshake or runtime enforcement.
- No cryptographic authentication or physical hardware evidence.
- No multi-step viability recursion, arbitrary agent count, or large-instance complexity claim.
- No production, municipal, water-quality, or industrial safety certification.

The first implementation's local authoring validation is reported in the PR. Exact remote-head CI and independent review are separate evidence gates; skipped workflows are not passes.
