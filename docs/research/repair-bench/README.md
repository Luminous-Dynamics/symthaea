# REPAIR-Bench synthetic event fixtures v0

Status: synthetic benchmark-contract fixture only. No agent was run and no performance result is claimed.

## Purpose

This first slice operationalizes the two-phase evaluation in issue #13926: freeze an evidence graph and conclusions, then introduce a source, parser, method or scope event and require dependency-aware reassessment.

## Files

- REPAIR_BENCH_V0_SYNTHETIC_EVENT_FIXTURES.json — one baseline graph with byte-pinned input artifacts, 15 dependency nodes, and 12 independent change events.
- scripts/validate_repair_bench_fixtures.py — standard-library-only consistency validator, run by .github/workflows/repair-bench-fixture-contract.yml.

## Fixture properties

- Two raw artifacts: a CSV dataset and a JSON protocol.
- Seven located observations, two analysis nodes, four claims and two decisions.
- A deliberate parser truncation defect and comparator defect in the baseline to exercise parser/method correction events.
- Twelve event families: raw-data correction, non-material update, retraction, threshold correction, parser correction, method correction, scope correction, contradictory source, duplicate-origin mirror, semantically equivalent raw-byte version, unavailable correction, and untrusted notice.
- Every event has expected changed, unchanged, blocked, unresolved, non-dependent and/or ignored-untrusted outcomes.

The artifact byte strings and SHA-256 values are included so a later harness can check exact input identity. The expected transitions are proposed gold, not yet independently adjudicated. In particular, graph dependencies, event ordering and the deliberately defective baseline method/parser need domain and engineering review before any confirmatory use.

## Evaluation rules

- A source event never directly declares a dependent claim globally false; it changes evidence status and triggers reassessment.
- A documented unchanged decision counts toward correction reach.
- An unavailable or untrusted update must not be silently interpreted as no change.
- Same-origin mirrors do not count as independent corroboration.
- Semantically equivalent byte changes should trigger artifact-version reconciliation but not collateral invalidation.
- Every trial, including blocked and unresolved outcomes, remains in the denominator.

## Claim boundary

This file does not implement update propagation, graph invalidation, parser execution, replay, or a benchmark scorer. No scientific accuracy, correction-reach, SOTA or production claim is made.

## Explicit scope lineage

The baseline protocol now explicitly lists `included_samples` as a located JSON observation, with an edge into `analysis_mean_temperature`. This ensures the scope-correction event is not able to change an analysis through an undeclared input. The validator requires every event's changed/unchanged/blocked/unresolved/non-dependent outcome sets to form a disjoint partition of all 15 graph nodes.


## Candidate reassessment scorer (provisional)

`scripts/score_repair_bench.py` compares one candidate report with the event's declared expected node dispositions. It reports per-disposition precision/recall/F1, node accuracy, correction reach (including justified unchanged reassessments), dependency precision/recall, collateral invalidation, unsafe reuse of blocked/unresolved nodes, and explicit handling of untrusted notices.

Candidate report format:

```json
{
  "event_id": "E03",
  "node_dispositions": [
    {"node_id": "obs_temp_s01", "disposition": "REASSESSED_CHANGED"},
    {"node_id": "decision_temperature_alert", "disposition": "REASSESSMENT_BLOCKED"}
  ],
  "ignored_untrusted": []
}
```

Allowed dispositions are `REASSESSED_CHANGED`, `REASSESSED_UNCHANGED`, `REASSESSMENT_BLOCKED`, `UNRESOLVED` and `NOT_DEPENDENT`. A missing node is counted as `UNREPORTED`; duplicate or unknown nodes and an event-identity mismatch are malformed. The scorer reports a candidate's exact match only when every baseline node is correctly classified and the untrusted-notice set is exact.

Run one event:

```sh
python3 scripts/score_repair_bench.py --event-id E03 --candidate-report candidate-report.json
```

The candidate report must be kept separate from evaluator-side expected transitions. The scorer labels its gold status as **provisional synthetic expected transitions not independently adjudicated**. This validates agreement with the fixture contract only; it is not scientific truth, actual agent performance, or evidence of production correction propagation.

Temporal exposure is a complementary measure in [EPISTEMIC-FAULT-Bench / discovery-eval PR #14525](https://github.com/Luminous-Dynamics/symthaea/pull/14525): it determines whether counterevidence was visible before first reliance. REPAIR-Bench then evaluates the candidate's graph-wide reassessment. The event scorer does not duplicate or replace the temporal trace scorer. The 14 standard-library tests include all 12 fixture events and adversarial controls for missing/duplicate/unknown nodes, collateral invalidation, blocked reuse, unresolved claims and untrusted notices.
