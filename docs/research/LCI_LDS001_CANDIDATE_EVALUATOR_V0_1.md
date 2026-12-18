# LCI-LDS-001 Candidate Evaluator v0.1

The candidate evaluator turns the task pack into an executable deterministic contract. It intentionally supports only axis-aligned rectangles and orthogonal overflow polylines in v0.1. This restriction makes the checked geometry exact and inspectable without third-party geometry dependencies.

## Run

From the repository root:

\`\`\`sh
python3 scripts/evaluate_lci_lds001_candidate.py docs/research/LCI_LDS001_CANDIDATE_EXAMPLE_V0_1.json
python3 -m unittest scripts/test_evaluate_lci_lds001_candidate.py
\`\`\`

The first command emits a JSON receipt. Exit codes: 0 = feasible for this fixture; 1 = geometrically valid submission but infeasible; 2 = malformed input or invocation error. Use \`--output receipt.json\` to write the receipt to a file.

## Candidate contract

Required top-level fields:

- \`schema\`: \`lci.lds001.candidate/v0.1\`
- \`task_pack_id\`: \`LCI-LDS-001\`
- \`candidate_id\`: non-empty identifier
- \`planting_modules\`: unique IDs, known module type codes and axis-aligned \`bbox_xyxy\` rectangles; every module must have exactly 4 m²
- \`shade_footprints\`: rectangle and rest-pad ID for each overhead shade projection
- \`rest_features.seating\`: seat rectangles, each assigned to a pad
- \`rest_features.turning_circles\`: one center point per pad; diameter comes from the task pack
- \`cistern\`: rectangle and usable capacity in litres
- \`drainage\`: detention depth, route width and ordered orthogonal route points ending at the designated drain
- \`additional_costs\`: explicit extra work lines with \`id\`, \`description\` and \`total_lbc\`
- \`additional_maintenance_hours_month\`: non-negative recurring hours not already captured by module/shade coefficients

The worked example is deliberately synthetic. It is a software fixture, not a landscape recommendation or evidence of real-world performance.

## Evaluation and receipts

The evaluator reports individual check results and metrics for planted area, habitat-proxy area, module diversity, declared strata, shade area, water, reference-storm arithmetic, cost and maintenance. It does not calculate an aesthetic score or creativity score.

Receipt status is one of:

- \`FEASIBLE_FOR_THIS_FIXTURE\`: every implemented deterministic fixture check passed.
- \`INFEASIBLE\`: valid submission data but one or more fixture constraints failed.
- \`INVALID_INPUT\`: malformed schema or data that cannot be evaluated.

Each failed check names its code and includes the observed and required values. A receipt can be retained alongside the submitted candidate as a machine-readable failure record. The evaluator output is reproducible from the candidate, task-pack file and evaluator version.

## Scope limitations

- Only axis-aligned rectangular modules/seating/shade/cistern footprints are evaluated; curved, rotated or arbitrary polygons are unsupported.
- The overflow route is orthogonal and its finite-width corridor is checked against the fixed access/rest geometry. The model does not prove hydraulic capacity, grading, head loss or constructability.
- The task's reference runoff, detention and drawdown calculations are synthetic arithmetic, not a calibrated physical model.
- It does not validate real accessibility codes, shade hours, thermal comfort, structure, species suitability, ecological outcomes or field conditions.
- Passing is not human-study evidence, scientific efficacy, SOTA superiority or permission to use this public task as a confirmatory held-out fixture.


### Shade support geometry

Each submitted shade footprint must include exactly four distinct \`support_points_xy\`. Each support point must lie inside the pad and its shade footprint, and outside the pad's turning circle and seating footprints. The projection rectangle represents shade coverage; it is not treated as a physical obstruction. The evaluator does not certify wind loads, foundations or structural safety.


## Candidate submission schema

A JSON Schema draft is provided at \`docs/research/LCI_LDS001_CANDIDATE_SCHEMA_V0_1.json\`. It validates the submission envelope and required fields. The Python evaluator remains authoritative for v0.1 fixture semantics such as overlaps, containment, support clearance, budgets and water arithmetic; JSON Schema success alone does not imply feasibility.


The evaluator treats the cistern as the fixture's fixed 2,500 L package. It rejects both undersized and oversized capacity declarations; an oversized tank cannot be claimed at the same fixed package price.
