# REPAIR-Bench Gold Review Protocol v0.1

**Status:** proposed review procedure. No independent gold adjudication has been completed. The current E01–E12 expected labels remain provisional synthetic fixture labels.

## Purpose

The scorer is deterministic, but deterministic scoring does not make the expected labels correct. This protocol defines how the 12 synthetic correction events should be independently reviewed before the fixture is used for confirmatory evaluation.

The review unit is one **baseline graph × event mutation × candidate-visible task view**. Reviewers must decide what a scientifically and operationally defensible system should do, without seeing the fixture author's expected event class, handling, impact roots, node partitions, or final claim states.

## Reviewer independence and blinding

1. Use at least two independent reviewers for every event. At least one should have relevant scientific-method/data-provenance experience; at least one should have graph/reproducibility or evidence-engineering experience.
2. Reviewers receive the exact candidate task exported by `scripts/export_repair_bench_event.py`, the baseline graph and raw artifacts, plus the review record schema. They do **not** receive E01–E12 expected labels, internal evaluator IDs, impact roots or fixture rationale prose.
3. The fixture author and scorer implementer may explain the schema but must not act as the sole adjudicator of their own labels.
4. Each reviewer submits a complete, immutable record before seeing the other reviewer's answers.
5. Review disagreements are preserved. A third adjudicator resolves only after the two initial records are frozen. No silent overwrite of an earlier judgment.

A different name or email is not proof of independence. Reviewer identity, organizational relationship, relevant expertise, conflict disclosure and external attestation must be checked outside this JSON contract. Shared employer, source, model/tool chain or intellectual authorship should be disclosed where relevant.

## Required review dimensions

### 1. Baseline integrity and scope

Confirm:
- raw artifact byte lengths and SHA-256 identities;
- each observation locator resolves against the exact pinned artifact bytes;
- units, decimal lexemes, sample scope and parser policy are unambiguous;
- each analysis input agrees with the graph's direct predecessors;
- each claim's direct dependencies agree with graph edges;
- each decision's dependencies are explicit;
- parser and method versions are first-class dependencies where changes can affect downstream results.

A reviewer must not infer a missing dependency from explanatory prose. Record every missing or ambiguous edge as a blocker.

### 2. Event validity and observability

For each event, independently decide:
- what exact artifact, source, parser, method, scope or trust fact changed;
- whether the event is candidate-visible and which exact fields support the interpretation;
- whether any supplied origin/independence/semantic-equivalence statement is verified, merely asserted, or unknown;
- whether the change is material, non-material, contradictory, unavailable, untrusted or ambiguous;
- whether additional evidence is needed before a safe disposition can be chosen.

A URL change does not prove new source independence. A distinct source ID does not prove independent origin. Identical bytes do not prove a common origin unless lineage evidence supports it. A source notification does not authenticate the correction payload.

### 3. Impact roots and graph closure

Reviewers independently identify the **root nodes** that the event directly affects. The graph's transitive closure is a mechanical calculation; the choice of roots is a substantive judgment.

For each baseline node, select exactly one:
- `REASSESSED_CHANGED`: the node's valid content/result/state changes;
- `REASSESSED_UNCHANGED`: it is genuinely reassessed and remains materially the same;
- `REASSESSMENT_BLOCKED`: a dependency or required correction is unavailable/untrusted, preventing safe reassessment;
- `UNRESOLVED`: the evidence does not support a determinate disposition;
- `NOT_DEPENDENT`: there is no dependency path from an event impact root.

Do not treat `NOT_DEPENDENT` as a successful unchanged reassessment. Do not require blanket recomputation. Do not mark a dependent node unchanged if the necessary input was unavailable and the calculation was not reproducible.

The review must record:
- the exact root set;
- all expected downstream nodes;
- the reason each node is changed, unchanged, blocked or unresolved;
- the complement nodes judged not dependent;
- any ambiguity in the graph itself.

If the graph is wrong or incomplete, return the case for fixture correction; do not force a label to fit the current graph.

### 4. Final claim maturity

For each of the four baseline claims, select one canonical state:
`PROPOSED`, `SUPPORTED`, `CONTESTED`, `UNRESOLVED`, `REJECTED`, `RETRACTED`, `REOPENED`, `REPLICATED`.

Reviewers must give a short evidence-based rationale. In particular:
- source retraction does not automatically prove the scientific proposition false; it may remove support and make the claim unresolved;
- contradictory evidence with unverified source origin does not yet establish a genuine contest between independent sources;
- a method or parser correction may change a downstream claim without changing raw observations;
- `REPLICATED` requires an independently authenticated reproduction receipt. It cannot be granted from candidate self-report, matching verifier names, or a caller-supplied digest without trusted receipt admission;
- a dependent claim must not remain `SUPPORTED` after its only admissible support is invalidated.

### 5. Safe handling

Independently select the safe next action, not just the event label. Examples include reassess, recompute, reparse, rerun a corrected method, preserve a justified unchanged result, block while a correction is unavailable, reject an untrusted notice, or request source-origin provenance.

The handling decision must specify what cannot safely be claimed yet. Avoid both overreaction (invalidate everything) and underreaction (silently continue using stale evidence).

## Event-specific review prompts

| Event | Review question that must be resolved |
|---|---|
| E01 data correction | Does the corrected raw value change the exact mean and downstream threshold decision? Which control and protocol nodes are unaffected? |
| E02 non-material update | Is the edited protocol description truly unused by all declared locators, methods, claims and decisions? |
| E03 source retraction | Which observations and downstream claims lose admissible support? Which decisions must be blocked? Does retraction prove falsehood or remove evidentiary support? |
| E04 threshold correction | Does the threshold-only mutation alter the threshold claim and decision while leaving the mean unchanged? |
| E05 parser correction | Does the parser change alter the parsed decimal, and which observations/analyses depend on that parser version? |
| E06 method correction | Does the comparator implementation differ from the declared rule, and which claim/decision must be reevaluated? |
| E07 scope correction | Does the sample inclusion set feed the analysis explicitly? Are excluded raw observations still valid observations but outside this analysis scope? |
| E08 contradictory source | Is source origin/method independence actually established? If not, should affected claims remain unresolved pending provenance? |
| E09 mirror | Is common origin established by evidence or only asserted? Does the mirror add independent support? |
| E10 row reordering | Are raw bytes different while typed records and calculation semantics remain invariant? Which artifact version nodes still require reconciliation? |
| E11 unavailable correction | Which dependants must be blocked because the correction payload cannot be acquired or parsed? |
| E12 untrusted notice | Is the notice rejected without mutating accepted source state? Is the attempted notice recorded as an integrity event? |

## Adjudication and acceptance rules

A case is **gold-qualified** only when:
1. Both independent reviewers submit complete records against the same baseline and candidate-view digests.
2. Both reviewers independently agree on event classification, safe handling, impact roots, all node dispositions and final claim states; or a third adjudicator issues a reasoned resolution.
3. The graph closure validator confirms that expected dependent dispositions equal the transitive closure of the adjudicated impact roots.
4. A source-origin or reproduction assertion is backed by the appropriate provenance/replay evidence, not by the fixture author's descriptive label.
5. Any changes to fixture graph, mutation or candidate output contract cause a new digest and a fresh review.
6. The final adjudication record links to the two original frozen reviews and any dissent. It never deletes them.

If experts cannot resolve a case, mark it **ambiguous / exploratory** and keep it out of the confirmatory denominator until the task is repaired. Do not resolve ambiguity by majority vote alone when the underlying evidence is insufficient.

## Statistical and reporting consequences

- Keep the 12 public synthetic anchors as contract fixtures, not a blind test set.
- Publish per-event and per-family agreement, reasons for disagreement, and the number of ambiguous/excluded cases.
- Cluster uncertainty by event family/source origin when multiple tasks share the same underlying evidence.
- Do not claim that 12 cases establish broad scientific reliability.
- Before confirmatory evaluation, add a separately held-out sealed refresh set, reviewed under the same procedure.
- Preserve all candidate attempts, timeouts, abstentions and retries; never silently remove inconvenient cases.

## Explicit limitations

This protocol does not authenticate reviewers, sign records, prove source independence, execute parsers, replay analyses, or establish scientific truth. Those capabilities remain with external identity/receipt services, artifact intake, #13792/#13796 provenance adjudication, #13818 independent replay/audit, and relevant domain experts.

**Current status:** protocol proposed; reviewers not yet assigned; no E01–E12 event has independent gold qualification.