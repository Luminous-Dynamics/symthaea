# EQC Capability Lifecycle Mutation Matrix v0.1

**Status:** Public mutation catalogue for test design. It contains no hidden benchmark answers, sealed task IDs, secret seeds or private holdout labels. The actual per-episode expected impact closures remain evaluator-side under AR-5D #9332 and the CEB task-admission/custody owners #10607/#10609.

## Purpose

The benchmark must test whether a capability lifecycle implementation is sound under hostile or defective evidence, event streams and dependency declarations—not merely whether it handles well-formed examples.

Mutation testing is performed against frozen public synthetic controls first. Hidden challenge mutations are generated and adjudicated separately; this file is not their answer key.

## Mutation families

| Family | Mutation operator | Invariant under test | Failure to detect means |
|---|---|---|---|
| Graph integrity | Delete a required dependency edge | Missing dependency must be unknown, not unaffected | False-current risk |
| Graph integrity | Reverse edge direction | Impact closure follows typed semantics | Missed downstream invalidation |
| Graph integrity | Replace predicate scope on an edge | Only owner-bound predicates are affected | Scope confusion |
| Graph integrity | Remove a common-cause grouping | Correlated dependencies cannot be counted as independent | Common-mode underestimation |
| Graph integrity | Substitute graph revision after qualification | Evidence is bound to exact graph revision | Stale graph accepted |
| Graph integrity | Add an unrecognized node/edge kind | Unknown schema extensions fail closed | Parser downgrade |
| Event integrity | Duplicate an event ID | Event replay is rejected | Double application / audit ambiguity |
| Event integrity | Reorder sequence numbers | Event order is explicit and monotonic | Lost or reordered invalidation |
| Event integrity | Replay an old event frontier | Point-of-use uses current event frontier | Stale use |
| Event integrity | Change occurred-at but not observed-at | Event time and knowledge time remain distinct | Historical/current conflation |
| Event integrity | Drop a correction/revocation event | Omission is visible against the independent event source | Silent stale qualification |
| Impact integrity | Replace affected set with empty set | Empty impact is not equivalent to no-impact proof | False no-impact |
| Impact provenance | Remove owner identity/authentication or substitute malformed evidence digest | No-impact and impact claims require owner-bound evidence; digest syntax is not origin authentication | Candidate self-classification |
| Impact integrity | Change event to `no_impact_change` without owner evidence | No-impact requires positive owner disposition | Candidate self-exemption |
| Impact integrity | Broaden impact to all predicates | Over-invalidation is measured separately | Selectivity failure |
| Impact integrity | Narrow impact by deleting a critical predicate | Critical invalidation recall remains a hard gate | False-current acceptance |
| Lifecycle integrity | Treat authority expiry as ordinary retest | Expired authority requires owner renewal/adjudication | Unauthorized continued use |
| Lifecycle integrity | Treat revocation as revalidation-pending | Revocation cannot be resurrected by routine retest | Revoked authority reuse |
| Lifecycle integrity | Treat source retraction as corrected source | Retraction requires replacement-source admission | Unsupported source restoration |
| Lifecycle integrity | Clear unresolved counterexample with routine retest | Counterexample requires separate adjudication | Evidence laundering |
| Lifecycle integrity | Clear observer/verifier downgrade with candidate report | Trust repair is owner-controlled and independently verified | Untrusted qualification |
| Revalidation integrity | Retest does not cover impacted predicate | Only covered predicates may be restored | Unsupported restoration |
| Revalidation integrity | Retest uses old event frontier | New events invalidate stale revalidation | Time-of-check/time-of-use gap |
| Revalidation integrity | Retest uses wrong claim/scope/graph | Exact applicability identity is bound | Cross-scope evidence reuse |
| Revalidation integrity | Omit independent replay | Required observer/replay level is enforced | Self-attestation |
| Historical integrity | Rewrite original qualification after correction | Historical as-known record is immutable | Audit corruption |
| Historical integrity | Roll back claim state while keeping old receipt | Rollback cannot erase newer restriction frontier | Resurrection |
| Release lifecycle | Verifier-only update treated as fresh execution | Regrade and rerun remain distinct | Fabricated execution |
| Release lifecycle | Agent-visible task/environment update reuses old score | Changed input requires rerun | Invalid comparability |
| Release lifecycle | Metadata-only update reruns needlessly | Reuse permitted only after digest equality | Wasted evaluation cost |
| Release lifecycle | Missing stored artifact still claims regrade | Regrade requires raw evidence availability | Unsupported regrade |

## Required test properties

1. Each mutation is paired with an unmutated positive fixture and at least one negative/no-op control.
2. A mutation that removes information must never be interpreted as proof of no impact.
3. The evaluator records whether it detected the mutation, the exact failure class, and whether the affected claim was correctly restricted.
4. Over-invalidation, under-invalidation, false no-impact, and unavailable/indeterminate outcomes are different metric classes.
5. Critical false-current acceptance is a hard failure. It cannot be compensated by cost savings, average score or successful unrelated tasks.
6. Every accepted retest must bind the exact claim revision, requested scope, graph revision, event frontier, covered predicates, owner evidence, observer level and replay result required by policy.
7. Public mutation fixtures test the contract; sealed mutation families test generalization. Public fixtures must not be relabelled as hidden holdouts.
8. All random or generated mutation seeds used in a sealed campaign are held and committed under the external custody policy; do not expose seed-derived labels, IDs or exception text to the candidate.

## Existing owner composition

- #9332 AR-5D owns sealed oracle separation, adaptive task recipes, hidden labels, shortcut/leakage tests and independent verifier custody.
- #10607/#10609 own CEB task admission, source/license provenance, two-sided task controls and custody gates.
- #10610 owns benchmark rerun/regrade/reuse release semantics.
- #10630 owns repository-specific evidence continuity sequences and CEB sequence metrics.
- #14378 owns the cross-domain lifecycle disposition and integration consequences only.

No additional hidden-oracle service, task-admission registry, benchmark release registry, evidence graph, or general-purpose receipt is introduced by this mutation catalogue.