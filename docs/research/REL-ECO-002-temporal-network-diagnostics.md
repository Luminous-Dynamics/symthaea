# REL-ECO-002 — Temporal interaction-network snapshots and rewiring diagnostics

**Version:** 1.0.0  
**Status:** v1.0 schema, synthetic oracle, and pure-std comparator implementation committed; compilation and full schema-engine validation outstanding  
**Owner:** `symthaea-ecology`  
**Parent:** #14502  
**Depends on:** REL-ECO-001 interaction-observation schema v1.1 in the stacked base branch

## Decision

Represent a network as a **context-bound survey snapshot**, not a bare adjacency list. Each snapshot binds site and spatial boundary, ecological context, time window, taxonomic resolution, network type, evidence class, survey protocol, effort, coverage, taxa (including isolated and non-detected taxa), explicit edge assessments, and provenance.

Separate:
- **Topology:** which typed links were detected or represented.
- **Strength:** how large a measured/estimated interaction was, with unit and normalization.
- **Node detection:** detected, not detected, or not sampled.
- **Evidence layer:** observed, inferred, simulated, or forecast.
- **Network semantics:** potential interactions versus realized interactions.

This follows recent ecological-network work distinguishing topology rewiring from strength rewiring and matching network representations to the ecological question. It does **not** claim superior ecological prediction.

## Critical semantics

1. Explicit `observed_not_detected` means the dyad was surveyed under the recorded protocol and no interaction was detected in that survey window. It does not mean permanent ecological absence.
2. A pair omitted from `edge_assessments` is **unassessed**. Never create a negative edge from omission.
3. A detected taxon with no positive edge remains an isolated sampled node. Do not manufacture a link to make the graph connected.
4. Taxon `not_detected` is not local extinction; `not_sampled` carries no detection evidence.
5. Potential-interaction and realized-interaction networks are not interchangeable. An inferred interaction is not an observed interaction.
6. Comparisons across evidence classes are refused; do not pool observed, inferred, simulated and forecast layers.
7. Strength is compared only when value, interaction type, unit, normalization and method are compatible. Different interaction types are never averaged together, even when their numeric units happen to match. Missing or incompatible strength leaves topology usable but strength **Unknown**. A valid strength summary retains its interaction type, unit, normalization and measurement method.
8. No scalar network-health, symbiosis or resilience score is defined.

## Snapshot schema

Normative shape: `crates/domains/symthaea-ecology/schemas/temporal-network-snapshot-v1.schema.json`.

The schema binds identity/time, site/context, taxonomic rank/authority/version, network type/directionality/vocabulary, evidence class, protocol/version/method/effort, coverage, pair scope, node statuses, explicit edge assessments, strength semantics and source provenance. Timestamps are canonical fixed-width UTC `YYYY-MM-DDTHH:MM:SSZ` values at whole-second precision; the typed validator parses calendar validity and rejects reversed or non-UTC windows.

The JSON Schema checks structure and evidence/status combinations. The implemented Rust semantic validator checks unique taxon IDs and edge keys; no self-edges in v1.0; endpoint references; sampled participants for observed non-detections; detected participants for observed positive links; observed detection-process metadata; count/fraction consistency; pair identity; valid canonical UTC calendar timestamps and time-window ordering. The comparator then applies cross-snapshot comparability gates.

## Comparison contract

The pure-std implementation in `crates/domains/symthaea-ecology/src/temporal_network.rs` returns a typed `Result<TemporalNetworkDelta, ComparisonError>`; incompatible comparisons return `ComparisonError::Incomparable(reason)` rather than a score.

### Preflight

Default v1.0 refuses comparison unless site/boundary/context, network type/directionality/vocabulary/scope, evidence class, taxonomy resolution, time-interval unit/length, protocol ID/version/method, effort unit/value, pair-scope ID and pair-assessment coverage match. Changed effort or pair coverage is Incomparable. Future harmonization must be explicit, reviewed and separately benchmarked.

### Topology

For observed snapshots:
- `observed_present` is a positive observed link;
- `observed_not_detected` is non-detection for that dyad in that survey;
- no record for a dyad means unassessed.

Report persistent positive links, positive-to-non-detection transitions, non-detection-to-positive transitions and matched assessment coverage separately. Call transitions **observed detection-status changes**, not colonization, extinction or permanent link loss.

Jaccard is `|E_before ∩ E_after| / |E_before ∪ E_after|` on comparable explicit edge sets. Empty union is **Unknown/null**, not 1.0. Do not manufacture a negative edge from missing data.

For undirected networks, canonicalize endpoints. v1.0 rejects self-edges and duplicate (source, target, interaction-type) keys. A future self-interaction use case requires a separately reviewed schema version.

### Strength

Report topology and strength separately. Compare strength only for persistent positive links with compatible units, normalization and method. Report the number and fraction of links with comparable strength. Missing or incompatible strength returns Unknown/incomparable while a valid topology result may remain. Never silently standardize unlike quantities.

### Nodes

Report detection-status changes independently. `not_detected → detected` means newly detected, not colonization; `detected → not_detected` means not detected in the later survey, not extinction. Isolated taxa remain nodes.

## Synthetic oracle

Fixtures under `crates/domains/symthaea-ecology/tests/fixtures/rel-eco-network-v1/` are synthetic, not field data. Pair-level expectations are in `comparison-cases-v1.json`.

Acceptance targets, not claimed results:
- 100% of incompatible-context pairs return Incomparable, not numeric turnover.
- 100% of omission/non-detection negative controls avoid unknown-to-absence conversion.
- 100% of outputs keep evidence layers separate.
- 100% of duplicate/self-edge controls are rejected.
- Stable, strength-only, link gain and survey non-detection cases match deterministic oracles.
- Empty-edge Jaccard is Unknown.
- No aggregate score conceals node detection, effort, coverage or taxonomy changes.

## SOTA comparison and claim ceiling

Recent literature distinguishes (a) topological from interaction-strength rewiring and (b) potential from realized interaction networks. REL-ECO-002's proposed contribution is narrower: a fail-closed, provenance-bound comparison contract and synthetic negative controls for sampling/evidence semantics. Predictive superiority can only be claimed after implementation is benchmarked against applicable reference models on versioned empirical data with spatial/temporal holdouts. REL-ECO-001 preregistration defines that evaluation ladder.

## Non-goals

No second ecology engine, extinction classifier, taxonomic authority, graph database, causal model, intervention recommender, field ingestion service or universal network-health score. This increment includes a typed validation/comparison implementation and synthetic fixtures; it establishes no biological or management efficacy. The 21 Rust tests are authored but have not been compiled or run in the current environment.

## References

- 2026 review, *The rewiring of ecological networks in a variable world*: https://www.nature.com/articles/s44358-026-00159-9
- 2025 perspective, *Tailoring interaction network types to answer different ecological questions*: https://www.nature.com/articles/s44358-025-00056-7
- Wesselkamp et al. (2025), *The ecological forecast limit revisited*: https://doi.org/10.1111/2041-210X.70049
- REL-ECO-001 benchmark preregistration: `docs/research/BENCHMARK-PREREGISTRATION.md`
