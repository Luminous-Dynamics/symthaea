# Rollout-closed decentralized policy profiles — v0.1

**Status:** bounded finite model checker. No consensus protocol, network runtime or production deployment is implemented.

## 1. Why a new verification layer is needed

PR #14604 shows how to synthesize and verify a complete decentralized policy profile over multiple local observation classes. But a complete profile is only safe when every agent executes that profile.

A real deployment may be staggered:
- some agents have received and installed the new profile;
- some remain on an older or fallback profile;
- a message, acknowledgement or activation command may be delayed or lost;
- an agent may restart and revert to a fallback.

Checking the candidate and fallback independently is insufficient. A mixed version can be unsafe even when both endpoints are safe.

## 2. Rollout-closed viability

Let N be the finite agent set. Let pi be a proposed policy profile and phi be a fallback profile. For each subset S ⊆ N, define the mixed profile:

    mix_S(pi, phi)_i = pi_i,   if i ∈ S
                     = phi_i,  otherwise

The rollout is closed only when:

    for every S ⊆ N:
        robust_viable(mix_S(pi, phi))

The robust verifier still quantifies over every declared hidden world and every nondeterministic outcome. All local policy tables remain indexed by their own observation classes. No evaluator world ID may enter a policy.

This finite closure test is a conservative safety precondition for staggered rollout. It avoids assuming an atomic commit, common clock or instantaneous global cutover. It does not prove a distributed consensus or transaction protocol.

## 3. Three-agent known-answer fixture

The fixture reuses the three-agent KCRV model from PR #14604:
- 3 agents;
- 2 local observation classes per agent;
- 8 hidden worlds;
- 64 world/joint-action rows;
- candidate profile: A=repair, B=repair, C=hold for both local observations;
- fallback profile: all agents hold.

There are 2^3 = 8 possible installation subsets.

For this specific model:
- the fully active candidate is robustly viable and has minimum progress 2;
- the empty-active fallback is robustly viable and has minimum progress 0;
- every intermediate subset is robustly viable;
- rollout coverage is 8/8 = 100%.

This result is fixture-specific. The policy uses no profile handshake or runtime communication in this reference; the verifier merely checks the consequence of each possible installation subset.

## 4. Negative control: safe endpoints, unsafe transition

A test mutation changes the outcome for:
- world w000;
- action vector A=repair, B=hold, C=hold;

so that this mixed outcome violates the invariant.

The fully active candidate (repair, repair, hold) remains safe. The empty-active fallback (hold, hold, hold) remains safe. But the subset where only A has installed the new profile is unsafe. The checker rejects rollout closure and emits the exact subset, hidden world, action vector and failure.

This is the central result: endpoint safety does not imply transition safety.

## 5. Receipt contract

The checker binds:
- canonical model SHA-256;
- candidate profile version and SHA-256;
- fallback profile version and SHA-256;
- every installation subset bitmask;
- active agent set;
- mixed profile SHA-256;
- robust viability result and minimum progress;
- counterexample world / action / outcome for each unsafe subset.

All subsets must be checked before the output may say rollout_closed=true. A search cap returns UNKNOWN_ROLLOUT and rollout_closed=null. The code does not treat a partial enumeration as a safe or unsafe full proof.

## 6. Relation to current research and industry

This problem is adjacent to, but distinct from:
- two-phase commit and distributed transaction protocols, which have separate timing, failure and liveness assumptions;
- MQTT QoS, which concerns transport delivery and does not provide application-level atomic policy activation;
- session-type protocol refinement, which checks legal message order but does not automatically prove mixed-policy viability;
- Yang–Yoshida local Mealy shields (PLACES 2026), which provide safe local action sets through a rectangular decomposition;
- RS-SDA* (IJCAI 2026), which exploits time-varying centralization while communication is available;
- decentralized contingency MPC, which preserves a feasible backup maneuver.

The potential contribution is narrower: exact verification over all mixed policy-installation subsets, built on the same local-information robust viability oracle and resource accounting. Do not claim consensus, atomic rollout or protocol synthesis as new.

## 7. Benchmark targets

For n agents, the rollout subset check contains 2^n states:
- n=3: 8 subsets;
- n=5: 32;
- n=8: 256;
- n=10: 1,024;
- n=16: 65,536.

Measure:
- rollout-closed fraction / number of safe subsets;
- first unsafe subset and minimal counterexample;
- fallback duration and progress lost during rollout;
- policy/model digest mismatches;
- verification time and memory;
- sensitivity to per-agent restart, stale profile, rollback and replacement versions.

A later version can add explicit message-delivery and timeout traces to model when agents learn that peers have installed a profile. This first version does not infer that acknowledgement implies common knowledge.

## 8. Reproduction

From the repository root:

    python3 tools/topo-adapt-benchmark/reference/verify_profile_rollout.py
    python3 -m unittest discover -s tools/topo-adapt-benchmark/reference -p 'test_profile_rollout.py' -v

The implementation uses the existing three-agent KCRV verifier. The only added fixture is the candidate/fallback profile bundle; it reuses the parent branch's three-agent world/outcome model.

## 9. Explicit limitations

- Finite three-agent model only.
- Checks all possible installed/uninstalled subsets, not all arbitrary message histories.
- Does not implement simultaneous activation, consensus, leases, clocks or cryptographic identity.
- Does not implement profile transfer, retries, rollback, agent restart or runtime enforcement.
- No arbitrary-horizon viability, stochastic communication probabilities, MAPF reproduction, physical operation, hydraulic validation or industrial safety case.

A successful result means only that every mixed installation subset is safe in the declared finite model.
