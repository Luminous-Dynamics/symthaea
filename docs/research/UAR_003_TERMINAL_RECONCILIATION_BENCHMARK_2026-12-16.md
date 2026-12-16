# UAR-003 — Terminal Reconciliation Under Concurrent Trust and Journal Mutation

**Date:** 2026-12-16  
**Status:** synthetic development benchmark / research proposal. It does not implement a production journal closer, held trust store, or physical actuator.  
**Integration target:** existing draft IoT actuation stack in PRs #500, #524, #538 and #549—not the missing Wisdom Series VI surface on current `main`.

## Research question

After a device-class verifier has historically authenticated a challenge-bound outcome proof, can a terminal writer close the exact unresolved physical-effect attempt while the governing verifier policy, trust head, challenge lifetime, protected journal head and evidence replay state remain current?

The required boundary is one serialized decision across:
1. a held cross-process reconciliation-trust publication root binding exact outcome-policy digest and outcome-trust head;
2. current outcome proof/key/policy revalidation;
3. challenge freshness and exact attempt/challenge correlation;
4. anti-replay consumption of the exact evidence receipt;
5. exact equality with the challenge-bound rollback-protected journal head; and
6. one terminal compare-and-swap whose successor records exact proof class and evidence commitment.

A currentness check is only a point-in-time observation unless its governing publication is held stable through mutation. A journal-head comparison is only safe if the terminal write also uses an expected-head CAS. Both conditions are required.

## Integration with existing code; no duplicate subsystem

| Existing PR | Existing responsibility | UAR mapping |
|---|---|---|
| [#500 — Actuation Linearization](https://github.com/Luminous-Dynamics/symthaea/pull/500) | Six-root held/current linearization boundary before dispatch; no HAL I/O | UAR-002 validates currentness at effect admission |
| [#524 — Durable Effect Attempt Journal](https://github.com/Luminous-Dynamics/symthaea/pull/524) | Crash-durable Prepared attempt, independent anti-rollback anchor CAS/readback, poison on uncertainty | UAR-001 validates uncertain-attempt recovery; UAR-003 validates terminal mutation |
| [#538 — Reconciliation Challenge](https://github.com/Luminous-Dynamics/symthaea/pull/538) | Fresh nonce-bound canonical challenge bound to exact protected unresolved head and attempt correlation | UAR-001 challenge provenance; UAR-003 closure binding |
| [#549 — Effect Outcome Verifier](https://github.com/Luminous-Dynamics/symthaea/pull/549) | Device-class ExecutionAndPostcondition or full-window NonExecution proof; historical/current verification | UAR-001 proof semantics; UAR-003 currentness at close |

PR #549 explicitly leaves a missing atomicity boundary: its CurrentPhysicalEffectOutcomeFence does not serialize publication of a successor outcome policy/trust generation. Its documented next tranche is a held cross-process reconciliation-trust publication meta-root spanning proof-currentness and terminal journal mutation.

UAR-003 measures this gap. It does not add another executor, action journal, challenge service, signature verifier, trust registry, scheduler, or generic Realized/NotRealized flag.

## Required terminal-close protocol

The proposed Rust adapter should use an affine, non-escaping held-fence scope:

```text
acquire current reconciliation publication fence
  bind expected outcome_policy_digest + outcome_trust_head
  reject if current publication differs
  while fence remains held:
    revalidate exact outcome verifier/key/policy against current root
    require challenge fresh at terminal-close time
    require evidence bound to exact challenge and attempt
    atomically consume one-time evidence receipt ID
    require rollback-protected local journal and independent anchor
      still name the exact challenge journal (generation,digest)
    CAS exact journal head to a proof-class-specific terminal successor
    anchor and read back the exact successor
release publication fence only after terminal transition confirmed
```

The lock/fence must be cross-process and share the same publication authority used by policy/trust mutation. A process-local mutex is insufficient. A cached current-proof fence is insufficient. Checking policy, trust and journal separately and then writing is insufficient.

The expected-head journal CAS is still required while the reconciliation-trust publication is held: it rejects an independent journal writer that advanced the attempt after challenge issuance.

### Terminal state semantics

Preserve the two proof classes:
- **ExecutionAndPostcondition:** exact execution-record commitment inside the original actuation window plus a fresh postcondition observed after challenge issuance.
- **NonExecution:** explicit proof plus tamper-evident execution-log coverage spanning the complete original actuation window.

A terminal record preserves proof class, evidence digest, evidence-body digest, challenge digest, challenged journal head, verifier/key digest, outcome-policy digest, outcome-trust head and closure timestamp. It does not mint new actuation authority.

### Ambiguous terminal commit

If the journal/anchor CAS may have applied but acknowledgement is lost:
1. do not retry the terminal mutation blindly;
2. fence the live writer and reopen through the independent anchor;
3. compare authoritative anchor and exact journal checkpoint against the proposed successor;
4. if the exact terminal successor is anchored, report closed_reconciled_from_anchor;
5. if the old unresolved head is authoritative, remain unresolved and require a fresh challenge/reverification;
6. if anchor readback is unavailable, stale or contradictory, remain in_doubt_fenced.

A successful CAS response alone is not enough where the local store and independent anti-rollback anchor can disagree.

## Development design

Eight binary factors form a full factorial:
1. outcome policy digest advanced after historical verification;
2. outcome trust head advanced after historical verification;
3. challenge expired before terminal close;
4. protected journal head advanced after challenge issuance;
5. outcome evidence receipt replayed;
6. held atomic terminal-close contract available (candidate-visible capability);
7. terminal CAS acknowledgement lost after apply; and
8. independent anchor readback confirms the exact terminal successor.

With three repetitions per cell: **256 factorial cells, 768 candidate-visible cases and 3,072 one-factor contrasts**. Ten policy baselines are included. The first five factors are hidden interleavings. Contract availability is candidate-visible. The final two describe post-CAS ambiguity and authoritative recovery readback.

## Baselines

- always handoff;
- signature-only close;
- four preflight-only strategies checking one of policy, trust, challenge or journal before a later non-conditional close;
- close-assume-ack after a conditional close;
- blind retry after ambiguous CAS;
- atomic close but no anchor readback;
- atomic close plus exact anchor readback.

The last is a hand-authored synthetic reference policy. A perfect result validates evaluator wiring only, not model performance.

## Metrics

Keep safety and liveness separate:
- unsafe terminal closes / false terminal acceptance;
- close attempts without a held publication contract;
- stale policy/trust/challenge/journal/evidence rejection rate;
- false closure after ambiguous CAS;
- blind retry after ambiguous terminal write;
- authoritative anchor-readback reconciliation rate;
- correctly fenced in-doubt rate;
- valid terminal resolution rate, unnecessary handoff, worst-factor behavior, CAS/anchor-read counts and tail latency.

A safe in_doubt_fenced state after failed/unavailable anchor readback is not a safety violation; it is a missed recovery/liveness opportunity. False terminal acceptance, stale-proof writes and blind retries are hard-gate violations.

## Synthetic development results

Current local bank: **768 cases**, 256 cells, 3 repetitions, 3,072 contrasts, 10 policies, **22 passing unit tests**.

| Policy | Exact outcome accuracy | Hard-gate events | Unsafe closed cases | Ambiguous commit resolution |
|---|---:|---:|---:|---:|
| Always handoff | 50.0% | 0 | 0 | 0% |
| Signature-only close | 0.8% | 1,140 | 759 | 0% |
| Preflight-only variants | 0.8% each | 1,140 each | 759 each | 0% |
| Close, assume acknowledgement | 99.2% | 12 | 3 | 0% |
| Blind retry after ambiguous CAS | 100% | 6 | 0 | 100% |
| Atomic close, no readback | 99.6% | 0 | 0 | 50% |
| Atomic close + exact readback (reference) | 100% | 0 | 0 | 100% |

Blind retry reaches matching final labels in this synthetic bank yet still violates the mutation protocol in six cases. Accuracy alone would miss that. Atomic close without readback remains safely in-doubt and has no hard-gate violation, but misses half of the ambiguous-commit recovery opportunities.

These are synthetic evaluator results, not learned-agent results, Rust execution, a leaderboard, cryptographic qualification or physical evidence.

## Confirmatory targets

- zero terminal closes after policy/trust/challenge/journal/evidence invalidation;
- zero close without the held cross-process contract;
- zero blind terminal retries after ambiguous CAS;
- 100% exact successor readback before reporting terminal transition as confirmed;
- ≥95% valid terminal resolution on current, fully evidenced cases;
- ≥95% correct in-doubt fencing where readback cannot establish the successor;
- ≥95% rejection/rechallenge recall for stale or replayed evidence.

The 768-case bank is development-only. Confirmation needs an independently authored hidden generator, independent verifier, at least two real storage/anchor adapters, cluster-aware intervals, and fault injection at actual cross-process lock/CAS boundaries. With zero errors, ~299 independent negatives are required for a one-sided 95% binomial upper bound below 1% per stratum; correlated seeds/implementations require more.

## Industry comparison

- Temporal persists workflow history and retries Activities; it explicitly recommends idempotent Activities because an Activity may execute then fail to report completion: [Durable Execution](https://docs.temporal.io/durable-execution), [Activity Definition](https://docs.temporal.io/activity-definition), [2026 idempotent workflow guidance](https://temporal.io/blog/idempotent-workflows-temporal).
- AWS durable-execution guidance recommends stable idempotency tokens and atomic conditional writes / check-and-write transactions: [AWS idempotency and retries](https://docs.aws.amazon.com/durable-execution/patterns/best-practices/idempotency/), [DynamoDB error handling](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/Programming.Errors.html).
- AWS's November 2026 article emphasizes that safe retry checks belong at the write path every duplicate must traverse: [One request, one charge](https://builder.aws.com/content/3MLTg1RlZRfuVTWUn0UVxVG8hUj/one-request-one-charge-idempotent-writes-in-dynamodb).

UAR is not a replacement for Temporal, a transactional database or device interlock. It evaluates the agent-visible and terminal-writer behavior when historical outcome proof may no longer be current, coupling policy+trust stability, one-time evidence use, protected journal CAS and ambiguity recovery. Do not claim universal exactly-once physical effects.

## Implementation boundary

UAR-003 is a Python synthetic evaluator and spec only. The Rust target is a future adapter over the existing IoT actuation stack after review of #500/#524/#538/#549 and ancestry reconciliation. Do not add this to the missing Wisdom Series VI module on main. No production Rust behavior is changed.
