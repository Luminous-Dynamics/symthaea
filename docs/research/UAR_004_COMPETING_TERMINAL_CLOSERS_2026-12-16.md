# UAR-004 — Competing Terminal Closers and Receipt/Journal Atomicity

**Date:** 2026-12-16  
**Status:** synthetic finite-state model / research proposal.  
**Integration:** additive qualification over the existing actuation owners in #500, #524, #538 and #549. No duplicate executor, journal, challenge service, trust registry or scheduler.

## Research question

When two independent workers attempt to terminally reconcile the same unresolved physical-effect attempt while the outcome policy/trust publisher races for the governing root, can the system guarantee exactly one terminal successor? What is the safe outcome at each crash boundary between evidence consumption, local journal CAS, independent anchor update and acknowledgement?

UAR-003 tests one closer's proof currentness at terminal close. UAR-004 tests contender multiplicity and serialization ownership.

## Required invariants

1. **Single terminal successor:** at most one closer transitions the challenged unresolved head to terminal.
2. **Single-use evidence:** a receipt ID cannot authorize more than one terminal transition within its replay scope.
3. **Publication-root stability:** the closer holds the exact cross-process policy/trust root through proof revalidation and journal mutation, or the mutation condition checks the exact root generation.
4. **Expected-head CAS:** terminal mutation compares exact challenged `(generation, digest)` and writes one successor.
5. **Monotonic fencing:** an expired holder cannot commit after a newer fencing epoch has been issued.
6. **Anchor continuity:** before mutation, the independent anchor must still name the challenged predecessor; pre-existing divergence is fail-closed.
7. **Anchor confirmation:** confirmed closure requires exact successor readback from the independent anchor.
8. **No blind retry:** ambiguous commit is resolved by readback, never by repeating terminal CAS because its acknowledgement was lost.

## Exhaustive development model

The local model enumerates all six linearization orders of three participants:

- terminal closer A;
- terminal closer B; and
- the outcome policy/trust-root publisher.

Each order is evaluated twice: both closers use the same receipt ID, and they use distinct receipt IDs. This gives **12 participant-order scenarios**. Each closer holds one shared publication-root scope while it revalidates currentness, checks the expected journal/anchor predecessor, atomically consumes the receipt with the local journal CAS, and writes/reads back the successor anchor. The policy/trust publisher uses the same root and cannot mutate through the held scope.

All modeled invariants pass: at most one terminal winner, no close after the publisher has advanced the root, and exact anchor agreement for every confirmed close.

## Crash windows

- **Local CAS applied, anchor not advanced:** receipt consumption and journal CAS have applied atomically, but the process stops before anchor update. The attempt remains `in_doubt_fenced`; a second closer observes the changed journal head and is rejected. It must not retry.
- **Anchor applied, ACK lost:** exact independent-anchor readback confirms the successor and yields `closed_reconciled_from_anchor`.
- **Pre-existing anchor divergence:** no terminal mutation is attempted.
- **Stale lease holder:** a holder with an older fencing token fails after a newer owner receives a higher epoch.

## Important storage assumption

The model treats evidence-receipt consumption and the local expected-head journal CAS as one atomic transaction in one consistency domain. A production adapter must prove that contract. If the receipt ledger and journal are separate, sequential `consume then CAS` can burn valid evidence before progress, while `CAS then consume` can leave a replay marker absent after the terminal record is written. Use an explicit recoverable reservation/commit protocol; do not describe two independent writes as atomic.

The independent anti-rollback anchor is a second durability domain. If it does not confirm the exact successor, the result remains fenced and unresolved.

## Confirmatory requirements

- Two OS processes and two hosts contending on the same attempt.
- Same receipt and distinct valid receipts against one expected journal head.
- Policy/trust rotation at lock acquisition, revalidation and commit boundaries.
- Lease expiry, fencing-token advance and late old-holder resumption.
- Crash injection before/after receipt+CAS transaction, anchor CAS and ACK delivery.
- Split-brain, delayed packet and stale/contradictory anchor reads.
- At least two independent storage/anchor adapters and a separate linearizability-history verifier.

## Claim ceiling

The local Python model exhausts transaction-level participant orderings and two selected crash windows. It does not enumerate arbitrary OS schedules, network partitions, lock starvation, or storage-engine internals. No Rust source was compiled, no cross-process primitive was tested, and no hardware/actuator was involved. This is synthetic model evidence, not production, cryptographic or physical-safety qualification.

The executable code, tests and deterministic report are in the v10 research package.
