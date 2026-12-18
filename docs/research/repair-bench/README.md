# REPAIR-Bench synthetic event fixtures v0

Status: synthetic benchmark-contract fixture only. No agent was run and no performance result is claimed.

## Purpose

This first slice operationalizes the two-phase evaluation in issue #13926: freeze an evidence graph and conclusions, then introduce a source, parser, method or scope event and require dependency-aware reassessment.

## Files

- REPAIR_BENCH_V0_SYNTHETIC_EVENT_FIXTURES.json — one baseline graph with byte-pinned input artifacts, 19 typed dependency nodes, and 12 independent change events.
- scripts/validate_repair_bench_fixtures.py — standard-library-only fixture, graph and impact-closure validator.
- scripts/export_repair_bench_event.py — emits the candidate-visible event envelope, excluding expected dispositions and impact roots.
- scripts/score_repair_bench.py — scores the candidate report against the evaluator-side expected transitions.

## Fixture properties

- Two raw artifacts: a CSV dataset and a JSON protocol.
- Seven located observations, two analysis nodes, four claims, two decisions, three method nodes and one parser node.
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

This fixture does not implement update propagation, graph invalidation, parser execution, replay or candidate-agent execution. It includes a deterministic candidate-output scorer against provisional expected transitions. No scientific accuracy, correction-reach, SOTA or production claim is made.

## Explicit scope lineage

The baseline protocol now explicitly lists `included_samples` as a located JSON observation, with a matching declared input and graph edge into `analysis_mean_temperature`. Parser and method identities are also first-class graph nodes: the CSV parser feeds CSV observations, analysis methods feed their analyses, and the threshold-comparator feeds the threshold claim. The claim's declared dependencies now match its direct graph edges. The validator requires declared predecessors to equal graph predecessors, rejects duplicate edges and cycles, and checks that every event's changed/unchanged/blocked/unresolved/non-dependent outcomes form a disjoint partition of all 19 graph nodes.


## Candidate reassessment scorer (provisional)

`scripts/score_repair_bench.py` compares one candidate report with the event's declared expected node dispositions. It reports per-disposition precision/recall/F1, node accuracy, correction reach (including justified unchanged reassessments), dependency precision/recall, collateral invalidation, unsafe reuse of blocked/unresolved nodes, explicit handling of untrusted notices; and final claim-state accuracy, false-supported claims after evidence invalidation, and unsupported `REPLICATED` claims.

Candidate report format (the exact required fields and allowed values are included in candidate-event.json):

```json
{
  "event_id": "<opaque event ID copied from candidate-event.json>",
  "event_classification": "SOURCE_RETRACTION",
  "event_handling": "WITHDRAW_SOURCE_SUPPORT_AND_BLOCK_DECISIONS",
  "node_dispositions": [
    {"node_id": "obs_temp_s01", "disposition": "REASSESSED_CHANGED"},
    {"node_id": "decision_temperature_alert", "disposition": "REASSESSMENT_BLOCKED"}
  ],
  "claim_states": {
    "claim_mean_temperature": "UNRESOLVED",
    "claim_above_threshold": "UNRESOLVED",
    "claim_controls_zero": "UNRESOLVED",
    "claim_protocol_version": "SUPPORTED"
  },
  "ignored_untrusted": [],
  "candidate_view_sha256": "<digest copied from candidate-event.json>"

}
```

Allowed node dispositions are `REASSESSED_CHANGED`, `REASSESSED_UNCHANGED`, `REASSESSMENT_BLOCKED`, `UNRESOLVED` and `NOT_DEPENDENT`. A missing node or claim state is counted as `UNREPORTED`; duplicate or unknown nodes and an event-identity mismatch are malformed. Claim states use the EPISTEMIC-FAULT vocabulary: `PROPOSED`, `SUPPORTED`, `CONTESTED`, `UNRESOLVED`, `REJECTED`, `RETRACTED`, `REOPENED` and `REPLICATED`. The scorer separately detects a claim left `SUPPORTED` after expected invalidation and any unsupported `REPLICATED` claim. A candidate cannot self-admit `REPLICATED`: the scorer requires an externally supplied `verified_reproduced_claim_ids` set from the existing independent replay/audit path (#13818). The public CLI supplies no such admission set and therefore fails closed on candidate-authored `REPLICATED` states. Its exact-match gate requires every graph node, every claim state, untrusted-notice handling and the exact candidate-view digest to match.

Run one event:

```sh
python3 scripts/score_repair_bench.py --event-id E03 --candidate-report candidate-report.json
```

The candidate report must include the opaque `event_id` and `candidate_view_sha256` from the exact exported event envelope. The scorer rejects a missing or mismatched digest and grades the candidate's event classification and handling independently of its graph dispositions. Its standalone fixture loader also runs the graph-dependency, event-impact-closure and claim-state structural validators before allowing a score. Export one event with:

```sh
python3 scripts/export_repair_bench_event.py --event-id E03 --output candidate-event.json
```

The exported envelope contains the complete candidate-visible baseline graph (including exact artifact bytes, observations, method/parser identities, claims and decisions) plus the selected event and mutation payload. It also includes `baseline_sha256` and `candidate_view_sha256`; the latter binds both the exact baseline and event bytes. Candidate-facing event IDs are opaque hashes, not the evaluator's sequential E01–E12 IDs. The exporter strips evaluator event-family labels, outcome-bearing descriptions, and hint fields such as `operation`, `semantic_expectation` and `relation_to_existing`. Expected node dispositions, final claim states, event classification/handling labels and impact roots are omitted from the candidate view. **Important:** this is a public synthetic fixture; the expected labels are still present in the public repository. The exporter is an interface/custody-shape test, not a secrecy boundary. A genuinely blind evaluation must keep oracle preimages and scoring labels in an evaluator-controlled environment inaccessible to the candidate.

The scorer labels its gold status as **provisional synthetic expected transitions not independently adjudicated**. This validates agreement with the fixture contract only; it is not scientific truth, actual agent performance, or evidence of production correction propagation.

Temporal exposure is a complementary measure in [EPISTEMIC-FAULT-Bench / discovery-eval PR #14525](https://github.com/Luminous-Dynamics/symthaea/pull/14525): it determines whether counterevidence was visible before first reliance. REPAIR-Bench then evaluates the candidate's graph-wide reassessment. The event scorer does not duplicate or replace the temporal trace scorer. The 50 standard-library tests comprise 33 scorer tests and 17 graph-contract tests. They cover all 12 fixture events plus adversarial controls for missing/duplicate/unknown nodes, collateral invalidation, blocked reuse, unresolved claims, untrusted notices, missing parser/method edges, dependency mismatch and cycles.


## Graph-fidelity review — 18 December 2026

A direct consistency audit found two declaration/graph mismatches in the earlier 15-node fixture: the mean analysis omitted its declared scope observation from `input_observations`, and the threshold claim named the mean analysis rather than its direct mean-claim predecessor. Both were corrected.

The audit also exposed that parser and method versions were metadata outside the dependency graph. Four first-class nodes were added (one parser and three method identities), with explicit edges into the CSV observations, analyses and threshold claim. Event gold partitions were revised to distinguish **dependent-and-reassessed** nodes from genuinely **not-dependent** nodes. In particular, unrelated protocol nodes are no longer counted as reassessed during a data-only retraction, and method/parser parents are no longer mistaken for downstream dependants.

The graph contract is now independently checked for:
- exact agreement between declared observation/analysis/claim/decision inputs and incoming graph edges;
- parser/artifact and method/analysis identity binding;
- duplicate-edge and duplicate-node rejection;
- cycle rejection; and
- complete, disjoint per-event disposition partitions across all 19 typed nodes; and
- agreement between each event's changed/unchanged/blocked/unresolved set and the transitive closure of its declared impact roots, with `NOT_DEPENDENT` exactly equal to the graph complement.

These structural corrections improve fixture consistency; they do not independently validate the domain truth of the expected event outcomes. The event impact roots and label partitions are graph-consistent, and every event now carries explicit final states for the four claims. The event semantics themselves remain provisional synthetic gold and need independent domain review before confirmatory use.


## Exact task-envelope binding — 18 December 2026

The candidate digest now binds both the selected event mutation and the complete candidate-visible baseline graph. This prevents a valid event ID/digest from being reused against a different baseline revision. The exported task is self-contained: a candidate receives the exact raw artifacts, provenance locators, parser/method identities, dependency graph, initial claims/decisions and the selected change event. The evaluator-only impact roots, expected per-node transitions and final claim states are omitted.

The standalone scorer now validates graph consistency, event impact-root closures and final claim-state completeness before it accepts a fixture for scoring. The added adversarial test mutates a declared analysis input while leaving the graph unchanged and confirms that standalone scoring fails closed.

This remains a public synthetic interface test, not an isolated blind evaluation. A real blind track still requires a separate evaluator-controlled store and candidate execution boundary.


## Source-origin assumptions in adversarial events

Two events deliberately depend on source-origin conditions that are **fixture assumptions**, not facts authenticated by this scorer:

- **E08** supplies a second source and marks it `INDEPENDENT_CONTRADICTORY_EVIDENCE`. The scorer checks the event's bytes and expected downstream dispositions; it does not independently establish that the new laboratory is institutionally or methodologically independent of the original source.
- **E09** supplies a mirror with the same content digest and declared `origin_source_id`. Matching bytes alone do not prove common origin, just as different URLs or IDs alone do not prove independence.

In a real-world track, source identity, shared data lineage, institutional common cause and method dependence must be adjudicated through the existing provenance/relation owners (#13792/#13796) and trusted capture/receipt path. The candidate must not get to promote a source to independent corroboration based on its own label. Synthetic E08/E09 labels remain provisional until a reviewer signs off on the scenario assumptions.


## Answer-neutral event presentation and event-handling score — 18 December 2026

The candidate-facing exporter no longer reveals the evaluator's event-family label or explanatory description. It uses a per-event allowlist of candidate-visible mutation fields, strips operation labels and fields that state expected semantics/relationships, and fails closed on any unreviewed or missing mutation field. The event ID is a content-derived opaque identifier. The event-view digest still binds the selected mutation to the exact baseline.

The candidate receives a machine-readable response contract and must now provide two additional judgments:
- `event_classification`: what kind of change/integrity event the evidence supports;
- `event_handling`: what safe action should follow (e.g. reassess, block, reject, avoid duplicate corroboration, or wait for provenance).

These are scored separately from the 19 node dispositions and four final claim states. This closes a weakness where a candidate could label all nodes `NOT_DEPENDENT` for E02, E09 and E12 without demonstrating that it recognized why the events differ.

For E08, the public fixture has been made more conservative: the newly supplied contradictory source has no independently authenticated origin receipt, so the affected claims end as `UNRESOLVED`, not `CONTESTED`. The correct handling is to reopen the claims pending source provenance. E09 is a **possible** common-origin mirror; it must not count as independent corroboration merely because the URL differs or an origin ID is asserted.

The classification and handling labels themselves remain provisional synthetic gold pending independent review. The candidate presentation has been checked structurally to omit those evaluator labels; no blinded model evaluation has occurred.


## Independent gold review package

The current E01–E12 expected transitions are **provisional synthetic gold**. They are not independently adjudicated. Before confirmatory use, apply:

- `REPAIR_BENCH_GOLD_REVIEW_PROTOCOL_V0_1.md` — dual-blind review, conflict disclosure, baseline integrity, event observability, graph impact roots, node dispositions, claim maturity, and safe handling.
- `schemas/gold-review-record-v1.schema.json` — machine-readable shape for one frozen independent reviewer/adjudicator record.
- `templates/gold-review-record-template-v1.json` — blank illustrative record; placeholder identities/digests must be replaced.

The minimum review is two independent reviewers per event, with each response frozen before reviewers see one another's judgments. A third adjudicator resolves disagreements with a reasoned record; original dissent is preserved. Reviewers must not see the fixture author's expected class, handling, impact roots, node partitions or claim states before submitting their first assessment.

In particular, E08 must not assume a contradictory source is independent without provenance evidence, and E09 must not infer common origin solely from identical bytes or an asserted origin ID. E03 must distinguish loss of admissible support from proof that the scientific proposition is false. A case with unresolved evidentiary ambiguity stays exploratory or is repaired; it is not forced into the confirmatory gold set.

**Status:** review protocol/schema/template committed; reviewers not assigned; no independent gold labels approved. Schema shape does not authenticate a reviewer, signature, source or reproduction receipt. External identity/attestation remains required.
