# Three-agent KCRV with multiple local observation classes — v0.1

**Status:** exact finite reference fixture and standard-library Python synthesizer. Not a runtime shield or a general Dec-POMDP solver.

## 1. What changed

The prior KCRV fixture had two agents and one observation class per agent. This fixture adds:
- three agents;
- two distinct local observation classes for each agent;
- eight hidden worlds covering every combination of the three binary signals;
- two actions per agent;
- all 64 deterministic local policy profiles;
- explicit nondeterministic adverse outcomes;
- exact per-action resource debit and protected-reserve receipts;
- local hold fallback and search-cap semantics.

The policy object is now a tuple of local functions:

    pi_A: {A0,A1} -> {hold,repair}
    pi_B: {B0,B1} -> {hold,repair}
    pi_C: {C0,C1} -> {hold,repair}

Each local function is constant on an agent's actual observation class. Evaluator world IDs are not permitted as policy inputs.

## 2. Exact fixture semantics

Each of the three agents has two observations, and all eight joint observation combinations occur as declared worlds. Each agent can choose hold or repair. Initial resources are 12 units; each repair consumes 2 units; the protected terminal reserve is 8 units.

For each world and each of the eight joint action vectors, the fixture declares all outcomes. A triple repair has two admitted outcomes:
1. a reserve breach (6 units remain, below the required 8);
2. an independent pressure invariant violation.

Other action combinations have a safe outcome, with the corresponding resource receipt. The checker verifies that debit equals the declared per-repair cost and that initial resource minus debit equals terminal reserve.

## 3. Exact enumeration result

Each agent has 2 observations and 2 actions, so it has 2^2 = 4 local policy functions. Across 3 agents:

    candidate profiles = 4 * 4 * 4 = 64

A profile is robustly viable only if every declared world and every outcome of its selected joint action is safe.

The exact enumeration yields:
- 64 complete profiles examined;
- 37 robustly viable profiles;
- 27 rejected profiles;
- 2 local observation classes per agent;
- both hold and repair appear in the marginal support of every agent;
- the marginal product includes unsafe (repair, repair, repair);
- 7 constant joint action vectors are safe in every world;
- maximum safe rectangular product cardinality is 4;
- three maximum rectangles tie, each covering 4/7 of the safe constant joint action relation;
- best complete decentralized policy minimum progress is 2 units;
- all-hold fallback is robustly safe but has zero progress;
- centralized world-aware upper bound minimum progress is 2, with aggregate worst-case progress 16 across the eight worlds.

There is a closed-form cross-check for the profile count. A local function that never repairs has one possible table (hold on both observations); a function that repairs at least once has three possible tables. A profile is unsafe exactly when every agent's local function repairs on at least one observation, because the world set includes all independent combinations of local observations. Therefore:

    safe profiles = 4^3 - 3^3 = 64 - 27 = 37

This independent combinatorial argument matches exhaustive enumeration. It is a fixture-specific check, not a general theorem for arbitrary observation correlations or transition tables.

## 4. Non-rectangularity and the correct deployment contract

Every agent's marginal supported action set is {hold, repair}. Their Cartesian product includes the unsafe triple repair. The exact safe constant joint-action relation contains seven of eight vectors.

A safe rectangular product must exclude repair for at least one agent. There are exactly three maximum rectangles, each with one agent fixed to hold and the other two unrestricted. Each has cardinality 4.

This must not be confused with the 37 viable local policy profiles. The two quantities live in different spaces:
- 37 counts complete local functions over two observation classes per agent.
- 7 counts constant joint action vectors.
- 4 counts the coverage of one maximum Cartesian rectangle.

A complete local policy profile can safely express observation-dependent asymmetric behavior, but it is valid only if all agents possess and follow the same pre-agreed profile. This reference does not implement profile negotiation, authenticated distribution, version synchronization, or runtime enforcement. A rectangular shield remains the safer comparison when agents must choose independently without a profile commitment.

## 5. SOTA and industry comparison

### Yang & Yoshida, PLACES 2026 — local Mealy shields

*Generating Local Shields for Decentralised Partially Observable Markov Decision Processes*, EPTCS 444 (2026), DOI 10.4204/EPTCS.444.1, arXiv:2604.06873.

The paper compiles a global shield process into a process automaton and global Mealy machine, then projects belief-style local Mealy shields that output per-agent safe action sets. It uses a maximum-cardinality Cartesian-product decomposition and PRISM for best/worst safety probabilities. Its MAPF case study reports a safety / shield-failure / reachability trade-off.

This is the direct rectangular-shield baseline. We do not claim local shield synthesis, belief-style projection, or maximum-cardinality rectangles as novel. Our fixture extends the comparison to multiple local observation classes and three agents, with exact complete-policy-profile counts, resource receipts, and a cap-to-UNKNOWN path.

Paper: https://arxiv.org/abs/2604.06873
Public implementation linked from the paper: https://gitlab.cs.ox.ac.uk/ug23hy/shield-process-compilation-pipeline/

### Studt & Schildbach, decentralized contingency MPC

*Provably Safe Decentralized Contingency MPC under State-Only Information and Limited Sensing for Nonlinear Multi-agent Systems*, arXiv:2608.30874 (31 Aug 2026).

This is a complementary control baseline. It constructs agent-wise safe sets with feasible contingency maneuvers and targets recursive feasibility, collision avoidance and convergence under local sensing without inter-agent trajectory communication. A meaningful KCRV tournament should compare:
- invariant / collision safety;
- fallback feasibility and fallback duration;
- progress and convergence;
- sensing assumptions;
- model mismatch and disturbance assumptions;
- compute and memory.

It is not an equivalent finite observation-table solver; its nonlinear dynamics and contingency-MPC guarantees should be compared on their own matched control testbeds.

Paper: https://arxiv.org/abs/2608.30874

### Yu et al., 3 December 2026 — evaluation integrity and corrected MAPF baselines

*Decentralized Hierarchical Attention Transformer for Multi-Agent Cooperative Path Planning*, Applied Sciences 16(23), 12026, DOI 10.3390/app162312026.

This recent study is valuable not only as a learned decentralized policy baseline, but as a lesson in evaluation design. It reports corrected valid-start scenarios, eight independently trained policies, 100 fixed evaluation episodes per policy, paired seed-bootstrap confidence intervals, Holm-adjusted tests, and leave-one-seed-out checks. It also documents how fixing a mean-pooling control that erased focal-agent identity removed evidence for an attention advantage; a separate wrapper correction changed hierarchy results. A centralized prioritized space-time A* reference reached 1.000 task and collision-free success, exposing a substantial decentralized gap.

We should therefore make model validity, actor-input boundaries, wrapper tests, baseline corrections, and paired seed-level confidence intervals first-class benchmark artifacts. A leaderboard score without these checks is not persuasive.

Paper: https://www.mdpi.com/2076-3417/16/23/12026

## 6. Benchmark methodology

### Deterministic exact lane

Use the v0.1 fixture as a known-answer control:
- exact complete profile count;
- zero false-viable profiles;
- every rejected profile includes a world / joint action / outcome counterexample;
- hidden-world leakage rejected;
- every nondeterministic outcome quantified;
- per-action resource debit and reserve receipt checked;
- candidate cap produces UNKNOWN_CAP_EXHAUSTED;
- no safe-action / fallback condition is never mislabeled as goal completion.

### Stochastic MAPF lane

Only after reproducing the Yang–Yoshida baseline:
- report collision / invariant violations;
- report shield failure / no-safe-action frequency;
- report fallback activations and duration;
- report goal completion and time-to-completion;
- report deadlock and livelock;
- report observation radius and local information-set cardinalities;
- use matched seeds and paired episodes;
- report seed-bootstrap confidence intervals and multiple-comparison corrections;
- preserve corrected scenario definitions and wrapper tests;
- separate centralized upper bounds from decentralized deployment policies.

Initial sample floor: at least eight independent training seeds and 100 paired fixed evaluation episodes per policy, increasing sample size until confidence intervals are informative for the effect size being tested. This is a starting protocol, not a claim that 800 total episodes are sufficient for every outcome.

## 7. Prospective targets

These are target criteria, not measured results:
- zero false-SAFE results across exhaustive finite support;
- bounded completeness on every fully enumerated policy class;
- zero hidden-world / evaluator-state policy inputs;
- a replayable counterexample for every rejected profile;
- explicit UNKNOWN on cap, timeout, unsupported state or incomplete transition support;
- publish the full safe relation, maximum rectangle coverage and every tied maximum rectangle;
- no false success claims from shield deadlock, fallback or abstention;
- stochastic policy results include paired confidence intervals, seed variance, held-out layouts and corrected scenario validity.

## 8. Scaling questions

The policy class grows as:

    N_profiles = product_i |A_i| ^ |O_i|

where |A_i| is agent i's action count and |O_i| is the number of local observation classes.

For three agents, two actions and two local classes, this is 64. For three agents with four local classes each, it becomes 4,096. For four agents with four local classes each, it becomes 65,536. A larger study should measure:
- generated policy count;
- verifier calls and candidate pruning;
- distinct local-history equivalence classes;
- world/action/outcome rows;
- peak memory;
- median / p95 / worst synthesis time;
- counterexample quality and refinement count.

A later CEGIS / SAT / SMT candidate generator may reduce search, but it must retain the independent exact verifier and UNKNOWN semantics. Do not infer scalability from the small v0.1 fixture.

## 8A. Minimum safe rectangular-mode cover

The three-agent exact verifier now computes a second factorization measure: the minimum number of safe Cartesian rectangles whose union covers the entire constant safe joint-action relation.

For the seven safe constant joint-action vectors:
- 27 possible nonempty Cartesian rectangles are enumerated;
- 19 are wholly contained in the safe relation;
- the exact minimum cover uses 3 rectangles;
- there are 25 distinct optimal three-rectangle covers;
- every optimal cover covers all 7 safe joint actions and admits no unsafe vector.

One intuitive optimal cover is:
- A=hold; B and C may independently choose hold/repair;
- B=hold; A and C may independently choose hold/repair;
- C=hold; A and B may independently choose hold/repair.

This shows how to retain the complete safe constant-action relation as a library of three local rectangular modes, instead of using one maximum rectangle that covers only 4/7 of the safe vectors.

**Important:** selecting or switching between those modes is still a coordination problem. The cover number does not prove that agents can agree on a mode or switch modes safely. That requires the rollout-closure and intermittent-coordination checks in PRs #14606 and #14609. The 25 optimal covers are different representations of the same safe relation, not 25 additional policies.

The implementation includes a cap on rectangle-candidate enumeration. If it is reached, the result is UNKNOWN_RECTANGLE_COVER, not a partial minimum cover.

## 9. Reproduction

From the repository root:

    python3 tools/topo-adapt-benchmark/reference/verify_three_agent_kcrv.py
    python3 -m unittest discover -s tools/topo-adapt-benchmark/reference -p 'test_three_agent_kcrv.py' -v

The fixture contains 8 worlds and 64 world/joint-action rows. The Python implementation uses the standard library only.

## 10. Claim boundary

This is a finite one-decision three-agent reference. It does not implement:
- arbitrary-horizon viability recursion;
- arbitrary agent count or observation topology;
- stochastic transition probabilities;
- continuous nonlinear dynamics;
- PRISM / probabilistic verification;
- profile handshake, identity, or runtime enforcement;
- MAPF baseline reproduction;
- hardware-in-the-loop or physical safety qualification;
- EPANET hydraulic validation or municipal control.

No SOTA superiority or industrial readiness claim follows from this fixture.
