# PDOM v0.7 — dependency-scoped change impact and selective requalification

**Date:** 17 December 2026  
**Status:** synthetic dependency model and local prototype; no external review or requalification performed.

## Paradigm shift

Static qualification treats a process as one indivisible certificate. That is often too coarse for evidence-rich systems: a seed-lot change should not automatically destroy an unrelated polymer bond result, while a firmware or calibration change may affect several claims.

PDOM v0.7 computes the dependency closure of a declared change and identifies the claims that require review. It does **not** grant, preserve or renew qualification.

Key statuses:
- INVALIDATED_REQUALIFICATION_REQUIRED: a declared changed scope or required evidence dependency intersects the claim.
- UNCHANGED_BY_DECLARED_CHANGE_NOT_REQUALIFIED: the model contains no declared dependency between this change and the claim. This is **not** an assertion that the claim remains valid or qualified.
- BLOCKED_UNCLASSIFIED_CHANGE: the changed property is not covered by the controlled scope registry; no claim may be treated as unaffected.
- BLOCKED_UNMAPPED_CHANGE_IMPACT: the property has a mapping, but the declared dependency model cannot account for its effect.

The overall successful result is IMPACT_ANALYSIS_COMPLETE_NOT_REQUALIFIED.

## Model

A versioned impact model contains:
1. Scope registry: changed source-property paths map to one or more impact domains.
2. Evidence DAG: each evidence item declares its affected domains and parent evidence dependencies.
3. Claims: each claim declares the evidence it requires and the domains that can invalidate it.

For a set of changed paths, the evaluator unions their domains, marks directly affected evidence, propagates invalidation to every downstream evidence descendant, and marks claims invalidated either by a sensitive-domain hit or by stale required evidence.

The model is fail-closed: duplicate JSON keys, duplicate identities, missing graph references, cycles, undeclared domains, unregistered changed paths and unknown fields are rejected or blocked.

## Synthetic demonstrations

| Change | Surface bond claim | PAW biological claim |
|---|---|---|
| Polymer material lot | Requalification required | Not affected by declared change; not requalified |
| Seed/cultivar lot | Not affected by declared change; not requalified | Requalification required |
| Surface endpoint method revision | Requalification required | Not affected by declared change; not requalified |
| PAW assay method revision | Not affected by declared change; not requalified | Requalification required |
| PAW storage protocol | Not affected by declared change; not requalified | Requalification required |
| Controller firmware | Requalification required | Requalification required |
| Adapter profile / telemetry mapping | Trace descendants invalidated | Trace descendants invalidated |
| Calibration reference | Measurement-dependent endpoints invalidated | Measurement-dependent endpoints invalidated |
| Unknown equipment property | Blocked; do not infer either claim unaffected | Blocked; do not infer either claim unaffected |

The sample substrate-lot result is in examples/substrate-lot-impact-result.synthetic.json. It invalidates the surface material identity, surface exposure, surface endpoint and surface analysis chain while leaving the PAW result untouched **by this declared change only**. The unknown path example blocks both claims.

These scenarios are synthetic fixtures, not actual qualification decisions.

## Assumptions and limits

The impact model is itself a controlled engineering artifact. An omitted dependency can create a false “unaffected” result. Therefore:
- Each scope registry and dependency edge needs an owner, review, version and digest in a production system.
- New change classes must be registered before use. Unknown property paths block.
- A domain expert must review the impact model against the actual method, equipment and material changes.
- A positive impact-analysis result is not a qualification receipt. Affected claims remain suspended pending the appropriate method, measurement, statistical, safety and external authority review.
- Unaffected claims remain exactly as they were; no requalification is implied.
- The prototype does not yet authenticate model authors, signatures or approval authority, nor connect to a real qualification registry.

## Benchmarks

Software conformance gates:
- 100% of frozen known-answer scenarios return the expected disposition and impacted claim set.
- Zero unknown change paths classified as unaffected.
- Zero missing or cyclic evidence dependencies accepted.
- 100% deterministic result under JSON object key-order permutations.
- Multiple simultaneous changes produce the union of their impact domains.
- A surface-only change does not invalidate a PAW-only claim, and vice versa, only where the frozen dependency model explicitly states this.
- Every output binds model and change SHA-256 digests.
- No result status contains QUALIFIED, PASS or RELEASED.

Future operational benchmarks, requiring real change histories, should include false-unaffected rate, false-invalidation rate, reviewer agreement, review minutes saved, repeat-test cost, time to requalify, missed downstream dependencies and model-maintenance cost. The target for false-unaffected on critical changes is zero. There is no evidence yet that this software saves time in production.

## Run

\`\`\`bash
python3 change_impact/pdom_change_impact_v0_1.py \\
  --model change_impact/fixtures/qualification_model.synthetic.json \\
  --change change_impact/fixtures/change_substrate_lot.synthetic.json \\
  --output change_impact/examples/impact-result.json
\`\`\`

Runtime uses Python standard library only. JSON Schema validation is optional and uses jsonschema declared in change_impact/requirements.txt.

## Integration boundary

PDOM v0.7 should compose with existing process identity, material registry, method registry, evidence DAG, metrology, lifecycle and comparative-claim owners. It is a dependency-impact evaluator over those objects, not a parallel registry or approval system.
