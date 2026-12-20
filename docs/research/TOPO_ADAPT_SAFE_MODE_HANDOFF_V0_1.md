# TOPO-ADAPT Safe Mode Handoff v0.1

**Status:** bounded research reference; not production control software.

## Research question

A minimum cover of safe local-action rectangles gives a compact library of admissible decentralized modes. It does not by itself make switching between modes safe. An asynchronous rollout can temporarily combine local projections from different modes, and that mixed state may admit a joint action excluded by either endpoint mode.

This lane studies how a finite controller can move local action envelopes from one safe rectangle to another without releasing its current safety restriction before the replacement is established.

## Model

The inherited KCRV fixture has agents A, B, C and local actions hold / repair. Its robust safe joint-action relation contains seven of the eight action vectors; the all-repair vector is unsafe in the finite outcome table.

Each agent receives one of two local projections:

- HOLD_ONLY: admissible action set {hold}.
- ALLOW_REPAIR: admissible action set {hold, repair}.

The catalogue is:

| Mode | A | B | C |
|---|---|---|---|
| ANCHOR_A | HOLD_ONLY | ALLOW_REPAIR | ALLOW_REPAIR |
| ANCHOR_B | ALLOW_REPAIR | HOLD_ONLY | ALLOW_REPAIR |
| ANCHOR_C | ALLOW_REPAIR | ALLOW_REPAIR | HOLD_ONLY |
| LOCKDOWN | HOLD_ONLY | HOLD_ONLY | HOLD_ONLY |

A projection state is admitted only if every joint action in the Cartesian product of the three local envelopes passes the inherited KCRV verifier across every declared world and every outcome. The implementation does not replace the outcome check with a hard-coded “one hold anchor” predicate.

## Anchor-handoff protocol

For a transition from ANCHOR_A to ANCHOR_B:

1. Install B's HOLD_ONLY projection for the new epoch.
2. Receive an acknowledgement bound to B, the exact projection digest, the epoch, and B's restart generation.
3. Only then install A's ALLOW_REPAIR projection.
4. Receive exact acknowledgements for the changed projection and unchanged participant projections before declaring the new mode fully confirmed.

The intermediate state is (HOLD_ONLY, HOLD_ONLY, ALLOW_REPAIR), which is at least as restrictive as the previous mode. The old anchor is never released before the replacement is positively acknowledged.

A repeated install of the same projection is idempotent and preserves a valid acknowledgement. A lost acknowledgement does not count as confirmation. A partition may leave the system in a safe partial state; the model makes no unconditional liveness claim.

## Restart rule

A restarted participant is modeled as reverting to HOLD_ONLY, incrementing its local generation, and invalidating its prior acknowledgement. The more restrictive projection is checked against the complete KCRV relation before it is accepted. Any later relaxation must again satisfy the target-anchor acknowledgement precondition.

This is an explicit environmental assumption, not a demonstrated hardware property. A real implementation needs a fail-safe boot path, durable generation handling, authenticated receipts, and fault-injection evidence.

## Finite results

- Eight possible local projection combinations are checked; seven are robustly viable and the all-flexible combination is rejected.
- All six ordered handoffs between distinct anchor modes have a restrictive-first sequence.
- LOCKDOWN is a safe convergence mode with a modeled path to an anchor mode.
- Known-answer traces include missing/lost acknowledgements, release-before-ack, stale projection digest, disconnected install, restart and re-attestation, and partition after the new anchor is acknowledged.
- The test suite checks every safe projection state against restart-to-hold for all three agents (21 restart cases).

The checker re-evaluates the full Cartesian action envelope after each accepted install/restart transition. Rejected events do not mutate the modeled projection state. Unknown event kinds and event-cap exhaustion return an unknown result rather than a success claim.

## Evidence boundary

This is a deterministic finite-state reference checker over the repository's synthetic KCRV model. It is not evidence of authenticated or Byzantine-resistant acknowledgements; correctness under arbitrary message duplication, delay, reordering, or concurrent leaders; crash consistency or a real device's restart-to-hold behavior; fairness, eventual delivery, bounded liveness, or wall-clock deadlines; or safe physical actuation.

The mode and projection digests are content identifiers in this reference model. They are not signatures, authorization tokens, or a substitute for key management.

## Relation to existing work

This work does not claim to invent decentralized shielding or local safe-action projection. Yang and Yoshida's 2026 paper compiles global shield processes into local shields for decentralized partially observable systems and is a direct conceptual comparator: https://doi.org/10.4204/EPTCS.444.1

The narrower question here is the finite protocol boundary between already-verified local action envelopes: which participant may be relaxed, under which epoch and exact acknowledgement, while a mixed configuration remains safe. The meaningful comparison is against naive rollout, a barrier/synchronous rollout, restrictive-first anchor handoff, and always-LOCKDOWN. This fixture makes no performance or SOTA-superiority claim.

## Generalization: intersection bridges and downward-closed safety

Represent a decentralized mode as a rectangular local-action envelope M = A1 x A2 x ... x An. Robust safety means every joint action in M satisfies every declared invariant for every modeled world and outcome.

This safety predicate is downward-closed: if M is robustly safe and each A'i is a subset of Ai, then M' = product(A'i) is also robustly safe, because M' is a subset of M. This follows directly from universal quantification over the admitted joint actions.

For two robustly safe source and target modes, Ms = product(Ai_source) and Mt = product(Ai_target), define the coordinate-wise intersection bridge B = product(Ai_source intersect Ai_target). If every local intersection is non-empty, B is a non-empty subset of both endpoint rectangles and is therefore safe.

This gives a general two-phase handoff:

1. Narrow source projections to B. Every partial installation is a subset of the safe source envelope.
2. Confirm all bridge restrictions.
3. Expand from B toward the target envelope. Every partial installation is a subset of the safe target envelope.

If any coordinate intersection is empty, this direct bridge does not exist. The protocol must find a route through another safe mode, synthesize an explicit recovery envelope, or reject the transition. It must not assume an empty local intersection is harmless.

**Scope distinction:** v0.1 implements and tests the single-HOLD-anchor protocol for this fixture. It does not yet implement generic intersection-bridge synthesis or the two-phase mode-lattice state machine. The argument above motivates the successor research task TOPO-MODE-LATTICE-001 (#14618).

## Next benchmark gates

1. Exhaustively enumerate event reorderings, duplicate installs, duplicate/lost ACKs, partitions, restarts, and stale epochs for larger agent counts.
2. Measure safety coverage, rejected-event rate, message count, worst-case safe partial duration, and recovery steps under explicit delivery/fairness assumptions.
3. Add model mutations and negative controls; require zero unsafe accepted transitions and fail-closed unknown behavior under caps.
4. Scale beyond three agents and two projection classes; report state-space growth and exact-search limits rather than hiding truncation.
5. Only after a real transport and restart-to-hold implementation exist, test crash consistency, authentication, replay protection, and hardware fault injection.

## Running

From the benchmark root:

```bash
python reference/verify_safe_mode_handoff.py
python -m unittest discover -s reference -p 'test_safe_mode_handoff*.py' -v
```

The checker imports reference/verify_three_agent_kcrv.py and consumes the pinned KCRV fixture plus fixtures/safe_mode_handoff_v0_1.json.
