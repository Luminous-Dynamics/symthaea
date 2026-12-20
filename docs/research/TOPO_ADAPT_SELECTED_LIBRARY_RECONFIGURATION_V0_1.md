# TOPO-ADAPT Selected-Library Reconfiguration v0.1

**Status:** bounded composition of the safe-library optimizer and acknowledged migration protocol. Not production control software.

## Research question

The full safe-mode lattice contains 19 robust rectangles and offers 342 ordered source/target transitions. A minimum safe cover can represent the entire robustly safe constant joint-action relation with only three rectangles—but only when the cover is selected for bridge connectivity.

This benchmark joins the library optimizer with the two-phase migration protocol. It asks whether a compact, fully connected minimum cover can preserve all safe constant joint actions while reducing the operational migration state space.

## Selected operational library

The pinned KCRV fixture contains 8 worlds and 64 world/action rows. The exact safe relation contains 7 of the 8 constant joint-action vectors; only all-repair is unsafe.

The selected three-mode library is:

| Mode | A | B | C |
|---|---|---|---|
| Anchor A | hold | hold / repair | hold / repair |
| Anchor B | hold / repair | hold | hold / repair |
| Anchor C | hold / repair | hold / repair | hold |

Its union covers all 7 safe constant joint-action vectors. Its bridge graph is a complete triangle. Every directed transition is a one-edge bridge handoff.

**Interpretation:** the three-mode library preserves the union of safe constant joint actions, but it does not preserve all 19 safe rectangles as separately selectable operational modes. This is deliberate compression of the control-mode library, not evidence that the omitted rectangles are unsafe or useless.

## Selected-library migration protocol

Each directed route uses the existing two-phase transaction:

1. NARROW from source to the coordinate-wise bridge.
2. Require exact bridge ACKs for all participants.
3. EXPAND from bridge to target.
4. Require exact target ACKs before completion.

During NARROW, every partial projection is a subset of the certified source mode. During EXPAND, every partial projection is a subset of the certified target mode. The migration engine checks every accepted INSTALL/RESTART state with the actual KCRV safety oracle.

The verifier also exercises:
- one lost ACK at each expected ACK position;
- restart of every participant at every nonterminal event prefix;
- the naive direct endpoint-update baseline in all agent orders for each selected mode pair;
- full-lattice metrics from the same model and fixture, so compression is compared against the broader mode set.

## Expected actual-fixture counts

The known-answer fixture pins:

| Measure | Selected three-mode library |
|---|---:|
| Safe joint-action vectors covered | 7 / 7 |
| Selected modes | 3 |
| Directed mode-pair migrations | 6 |
| Bridge edges per route | 1 |
| Projection installs | 12 |
| ACK messages | 24 |
| Total control messages | 36 |
| Event prefixes checked | 48 |
| Unsafe prefixes | 0 |
| Single-ACK-loss trials / recoveries | 24 / 24 |
| Restart-prefix/participant trials / recoveries | 108 / 108 |

The full 19-mode lattice baseline has 342 ordered mode-pair routes, 1,076 projection installs, and 2,248 ACKs in the shortest-hop schedule. The selected three-mode library has fewer *operational modes* and therefore fewer mode-pair migrations; it is not a drop-in replacement when an application needs all 19 rectangles as independently addressable modes.

On the selected library, the naive direct update baseline checks 36 endpoint-update orders (six agent permutations for each of six directed mode pairs). It is unsafe in 18 of them: the old anchor can be relaxed before the new anchor becomes restrictive. All six pairs have three unsafe direct-update orders. The bridge protocol checks all 48 event prefixes and expects zero unsafe prefixes.

The 98.9% aggregate install reduction against the 19-mode graph should therefore be interpreted as **library compression**, not an isolated algorithm speedup. Separately, average installs per migration fall from 1,076 / 342 = approximately 3.15 to 12 / 6 = 2.00, a 36.4% reduction per selected mode-pair route. The selected library also reduces the number of independently selectable mode pairs from 342 to 6.

## Paradigm implications

### Library selection and deployment are one problem

The result argues against selecting a minimum safe cover solely by rectangle count. A cover with full action coverage but disconnected bridge graph can be unusable as an operational policy library. The next objective should include connector augmentation, connectedness, all-pairs communication cost, temporary utility loss, and restart recovery.

### Preserve choice where it matters

The three-anchor library is a compact, universally interoperable baseline. Applications needing finer operating points can keep the full 19-mode lattice or add connector/utility modes under a Pareto frontier. The optimizer should expose the trade-off between library size, available behaviours, migration connectivity, and cost rather than forcing one universal compression ratio.

### Next representation: temporal contracts

The static action-set library cannot express "agent B yields until A clears" or "agent C maintains a reserve until the system returns to a certified region." The next representation should use certified local temporal contracts with assume-guarantee composition, then apply the same library-connectivity and reconfiguration analysis to those contracts.

## Benchmark gates

- 100% of robustly safe constant joint actions covered by the selected library.
- Zero false-safe rectangles and zero unsafe accepted migration prefixes.
- All selected mode-pair migrations complete under the declared eventual-delivery schedule.
- Exhaustive ACK-loss and restart-prefix recovery on finite fixtures.
- Separate counts for installs, ACKs, retries, restarts, and reconnects.
- Exact comparison against the full lattice, anchor-only handoff, naive direct rollout, and barrier switch.
- Search caps return UNKNOWN, never partial success.
- Scale at 10 agents × 2 actions, then 6 agents × 3 actions; report rectangle/cover counts and memory before any scalability claim.

## Related work and SOTA boundary

- Yang & Yoshida, *Generating Local Shields for Decentralised Partially Observable Markov Decision Processes*, PLACES 2026: https://doi.org/10.4204/EPTCS.444.1. Local shield synthesis and local action projection are established; this work focuses on choosing deployable safe mode libraries and migrating between them.
- Adalat et al., *Contract-Based Compositional Shielding for Safe Multi-Agent Reinforcement Learning*, 2026: https://arxiv.org/abs/2606.14130. Temporal-contract vertices are the most important next extension beyond static rectangles.
- R3R, *Decentralized Multi-Agent Collision Avoidance with Infinite-Horizon Safety*, 2026: https://arxiv.org/abs/2510.06436. This is a stronger continuous-control safety result on a different task; no direct superiority claim is made.
- Wei et al., *Verifiably Safe Decentralized Control via Event-Triggered Topology Switching*, 2026: https://arxiv.org/abs/2611.23415. A comparator for event-triggered communication and safety-margin-driven reconnects.

## Running

From the benchmark root:

    python reference/verify_selected_library_reconfiguration.py
    python -m unittest discover -s reference -p 'test_selected_library_reconfiguration.py' -v

The unit tests use a synthetic one-world relation for deterministic testing. The command above runs the integrated selection and migration checks against the pinned eight-world KCRV fixture.
