# TOPO-ADAPT Safe Mode Lattice v0.1

**Status:** bounded research reference; not production control software.

## Problem

The anchor handoff prototype in #14617 is correct for its three-agent HOLD_ONLY anchor catalogue, but it is a special case. A general transition compiler should operate on verified local action envelopes, discover every safe rectangular mode, and find safe routes when the source and target have no direct coordinate-wise intersection.

## Mode model

A mode is a rectangular product M = A_1 x ... x A_n where each A_i is a non-empty subset of the local action catalog for agent i. It is robustly safe exactly when every joint action in that Cartesian product passes the existing KCRV verifier across every declared world and outcome.

For the current finite fixture, there are 3 non-empty subsets per two-action agent and 3 agents, so 27 candidate rectangles. Eight include the all-repair vector and are rejected. The other 19 are safe.

## Downward-closed safety

If M = product(A_i) is robustly safe and A'_i is a subset of A_i for every agent, then M' = product(A'_i) is also safe because M' is a subset of M. This holds for universal robust safety over a fixed model, not for expected reward or average-case safety.

For safe source and target modes S and T, their direct bridge is B_i = S_i intersect T_i for each agent. If every B_i is non-empty, the bridge rectangle is non-empty and is a subset of both safe endpoints.

Two-phase handoff:

1. Narrow from S to B one agent at a time. Every intermediate rectangle is a subset of S.
2. Confirm the bridge projections.
3. Expand from B to T one agent at a time. Every intermediate rectangle is a subset of T.

If a coordinate intersection is empty, there is no direct bridge. The compiler searches the graph of safe rectangles, with an edge when all coordinate intersections are non-empty, and routes through intermediate safe modes. If no route exists within the search cap, it returns UNKNOWN or NO_SAFE_ROUTE; it must not claim a safe transition.

## Exact finite result

The fixture's 27 candidate rectangles produce 19 robustly safe modes. The bridge graph is connected. Across all 342 ordered source/target pairs between distinct modes, 138 have direct bridges and 204 require at least one intermediate mode. The shortest-path diameter is 3 edges, with path-length distribution: 138 pairs at distance 1, 180 at distance 2, and 24 at distance 3. Across all 342 compiled source/target routes, using deterministic SHA-sorted mode IDs, the compiler emits 570 bridge edges and 1,076 projection updates (538 narrowing, 538 expansion); no route needs more than 7 projection updates. The route update-count histogram is 1:60, 2:72, 3:68, 4:72, 5:46, 6:18, 7:6.

The reference compiler exhaustively checks every partial narrowing and expansion rectangle for every ordered mode pair. An independent evaluation of the actual fixture checked 3,420 partial narrowing/expansion rectangles and found zero unsafe intermediate states. Its known-answer fixture pins the current KCRV model digest and asserts the full mode and path counts above.


A concrete no-direct-bridge example is (H, H, R) -> (R, R, H). With deterministic SHA-sorted mode IDs, the compiler routes through (H, {H,R}, {H,R}) and ({H,R}, {H,R}, H), for three bridge edges. Every intermediate rectangle remains safe; no direct coordinate-wise intersection exists between the endpoints.

## Limits

This is a local action-envelope abstraction. It does not yet synthesize observation-dependent policies, handle continuous actions, prove message authentication, prove crash consistency, or provide liveness under an unbounded communication model. Projection ACKs are modeled as protocol events elsewhere; this compiler only proves the finite admissible-envelope path.

## Comparison and next research

Compare the lattice route against direct anchor handoff, release-first mutation, atomic/barrier rollout, and always-lockdown. Report mode count, candidate count, pair reachability, shortest path, per-edge install count, acknowledgement count, explored state count, and UNKNOWN rate under explicit caps. For scale, increase agents and per-agent action catalog size and publish exact search growth before introducing symbolic compression.

## Running

From the benchmark root:

```bash
python reference/verify_safe_mode_lattice.py
python -m unittest discover -s reference -p 'test_safe_mode_lattice.py' -v
```

The verifier imports `reference/verify_three_agent_kcrv.py` and consumes `fixtures/kcrv_three_agent_multi_observation_v0_1.json` plus `fixtures/safe_mode_lattice_v0_1.json`.
