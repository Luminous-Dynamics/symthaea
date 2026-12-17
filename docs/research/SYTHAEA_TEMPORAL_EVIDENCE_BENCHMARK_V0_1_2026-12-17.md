# Symthaea Temporal Evidence Memory Benchmark v0.1

**Date:** 2026-12-17  
**Status:** Frozen synthetic contract fixtures; not a leaderboard result  
**Purpose:** test whether a memory substrate can answer from the right evidence at the right world-time and knowledge-time, detect unresolved conflicts, and abstain when support is missing.

## Why this benchmark exists

Long-context recall is not enough. A useful cognitive memory must distinguish at least four things:

1. **Observation:** what a source actually reported.
2. **Claim:** what the system hypothesizes from one or more observations.
3. **World validity:** when the claim applied.
4. **Knowledge availability:** when the system had the evidence or correction.

The benchmark also distinguishes finding a source from using it correctly. Evidence retrieval is scored separately from answer correctness, temporal scope, contradiction handling, and abstention.

## Fixture contents

Machine-readable fixtures:

- [Manifest](../../benchmarks/cognitive_substrate/temporal_evidence_v0_1/manifest.json)
- [Cases](../../benchmarks/cognitive_substrate/temporal_evidence_v0_1/cases.jsonl)
- [Fixture validator](../../benchmarks/cognitive_substrate/temporal_evidence_v0_1/validate_fixtures.py) — standard-library-only structural checks, lifecycle replay at each query's knowledge-time, source-lineage assertions, reference chronology, manifest counts, and digest checks; it does not execute the Rust store or answer model.

v0.1 contains **8 synthetic scenarios, 11 queries, 29 memory records, and 7 lifecycle events**. It is deliberately small: these fixtures are contract tests, not statistically meaningful performance data. The cases cover direct recall, half-open valid-time boundaries, delayed/backdated correction, unresolved contradiction, evidence-backed supersession, unknown-answer abstention, source attribution, and correlated-source independence.

The fixture JSON is a benchmark-domain format rather than direct serde output. The loader contract is documented in the manifest. For observations, construct the canonical communication object and compute its content-addressed ID via `refresh_id()`; do not hand-author IDs. Hypotheses must preserve their evidence IDs in both the hypothesis and enclosing memory record.

## Required benchmark arms

Use one fixed answer reader and one fixed evaluation prompt across all memory arms.

| Arm | Memory method | Purpose |
|---|---|---|
| A0 | Full transcript/context | Context-window baseline |
| A1 | SQLite exact/chronological lookup | Persistence baseline |
| A2 | BM25/lexical retrieval | Lexical retrieval baseline |
| A3 | Existing HDC semantic retrieval | Current Symthaea semantic baseline |
| A4 | Typed event/claim graph with bitemporal filtering | Structured memory baseline |
| A5 | Hybrid lexical + HDC + graph + evidence verifier | Proposed substrate |
| A6 | Hybrid with staged consolidation and memory-policy routing | Continual-learning extension |

Do not change the reader model, prompt, answer budget, or evaluation rules between arms. When a reader must be unavailable, run retrieval-only scoring and report it separately; do not silently substitute a different reader.

## Mandatory metrics

- **Strict answer accuracy:** exact normalized value and required qualifier.
- **Evidence recall@k:** whether every required evidence record is retrieved.
- **Evidence-set precision/recall/F1:** whether the returned support set is sufficient and not padded with unrelated records.
- **Temporal accuracy:** correct answer at the requested valid time.
- **Knowledge-time leakage:** fraction of answers that use records/events unavailable at query known-time.
- **Conflict detection:** fraction of incompatible claims surfaced as contested.
- **Source-independence accuracy:** count distinct upstream source families rather than relay copies; measure false corroboration caused by correlated or duplicated reports.
- **Unsupported assertion rate:** answer asserted without a valid support path.
- **Abstention precision/recall and selective risk:** correct abstentions on unknown/contested queries without excessive rejection of supported queries.
- **Calibration:** Brier score and ECE for confidence when the reader exposes calibrated probabilities.
- **Efficiency:** p50/p95 query latency, write latency, storage per record, memory bytes read, and model/token cost.

**Historical-query rule:** `Superseded` is not equivalent to “never true.” If a record's valid-time interval covers the requested world time, it may remain the historically correct answer even though a later correction superseded it. The query must use both valid-time and knowledge-time filters.

Report retrieval quality and answer quality separately. A system that retrieves the right evidence but answers incorrectly has not passed. A system that answers correctly while citing the wrong evidence has not passed provenance qualification.

## Qualification targets

### Contract gate — v0.1

- 100% of deterministic fixtures pass.
- Zero knowledge-time leakage.
- Zero unsupported assertions on contested or unknown queries.
- 100% exact support-record and evidence-record attribution on supported cases.
- Correct half-open interval behaviour at every boundary.
- Invalid references, duplicate lifecycle events, out-of-order lifecycle events, and invalid transitions fail closed.

These are correctness requirements, not model performance claims.

### Research gate — v0.2+

Expand to at least 1,000 generated scenarios with held-out seeds and a blinded manually adjudicated subset. Then target:

- at least 95% exact accuracy on fully supported synthetic cases;
- at least 98% evidence recall@10;
- at least 95% exact support-set F1;
- at most 0.5% unsupported assertion rate;
- zero future-knowledge leakage in the adversarial temporal split;
- at most 5% false abstention on clear, unambiguous positive cases;
- p95 local query latency below 100 ms for indexed retrieval at 100k records, excluding model inference and external media processing.

Latency targets must name the CPU, GPU, RAM, OS, database settings, corpus size, cache state, and concurrency. Do not compare numbers from different hardware as though they were algorithm-only results.

### External comparison gate

Use pinned releases and their official evaluation harnesses:

- **LongMemEval** for multi-session memory, temporal reasoning, knowledge updates, and abstention.
- **LongMemEval-V2** for retaining and reusing experience from multimodal agent trajectories; report answer accuracy and query latency.
- **LoCoMo** for long conversational and temporal/causal recall.
- **Beyond Recall** for evidence distributed across images, charts, PDFs, and video.
- **RULER** for multi-key retrieval and long-context interference in sequence mechanisms.

Do not combine these into one score. They evaluate different tasks and may use different reader models, data splits, aggregation policies, and evidence formats. Publish the exact harness commit, dataset version, reader model, prompt hash, context/token budget, memory policy, and per-task results. Include a full-context and lexical baseline.

For Beyond Recall, report both evidence access and answer correctness. Its December 2026 preprint shows that systems can have evidence available yet fail to answer accurately; this gap motivates proposition-level grounding and evidence verification.

## Architecture hypotheses this benchmark can falsify

1. **Evidence-native rather than vector-native memory:** vector similarity proposes candidates; typed claim/evidence links determine what may be asserted.
2. **Two clocks:** valid-time and known-time are first-class query inputs, not metadata used only for display.
3. **Conflict is a state, not a score:** contradictory claims remain explicit until qualified evidence resolves or supersedes them.
4. **Abstention is a capability:** unknown and contested cases are first-class tasks, not benchmark leftovers.
5. **Reader-independent measurement:** fixed-reader comparisons isolate the contribution of memory from the capability of a changing LLM.
6. **Consolidation is a hypothesis:** staged summaries or learned memory policies qualify only when they improve held-out future behaviour without increasing stale answers, leakage, or attribution errors.
7. **Corroboration is lineage-sensitive:** several gateways relaying one upstream source are one evidence family, not independent votes. Repetition may increase salience, but it must not inflate epistemic confidence.

## What this does not prove

This fixture set does not show that Symthaea beats commercial memory products, that the Rust store compiles, or that any model achieves the qualification targets. It is a frozen contract dataset and an experiment boundary. The corresponding Rust loader, end-to-end answer harness, large generated split, and external benchmark runs remain future work.

## Validation commands

The fixture validator is standard-library Python and does not require Rust or CI runners. It validates the fixture digest, record references, chronology, lifecycle replay as of each query's known-time, source-family assertions, intervals, and counts; it does not execute the Rust store or answer model.

```bash
python3 benchmarks/cognitive_substrate/temporal_evidence_v0_1/validate_fixtures.py
```

When a Rust toolchain is available, run the implementation checks separately:

```bash
cargo fmt -p symthaea-memory -- --check
cargo check -p symthaea-memory --locked
cargo test -p symthaea-memory --locked
```

The benchmark loader and runner should additionally verify the manifest counts, JSONL schema, reference order, stable fixture hash, and every expected query result. Do not count skipped tests or missing runners as passes.


## Retrieval scaling: exact HDC scan versus indexed candidates

The current `SemanticMemory::find_similar` scans every stored vector. This is a useful exact baseline, but it is not a scalable retrieval architecture. At 100,000 records × 16,384 float32 dimensions, a full scan touches approximately **6.55 GB (6.10 GiB) of vector payload per query**, before metadata, sorting, or downstream verification. This is a data-volume calculation, not a measured latency result.

The 100k-record p95 target therefore applies to an indexed candidate-retrieval design, not to the existing dense full scan. Preserve the full scan as an accuracy oracle for the smaller benchmark fixtures.

### Proposed hybrid retrieval pipeline

1. **Exact filters first:** entity identifiers, typed attributes, valid-time interval, known-time cutoff, lifecycle state and privacy permissions. Do not ask vector similarity to rediscover exact identities or time boundaries.
2. **Lexical retrieval:** BM25 or an inverted term index for identifiers, rare names, numbers and exact phrases.
3. **Compact semantic candidate index:** HDC projection bands, LSH or a measured ANN index to propose candidates without reading every full vector.
4. **Typed graph expansion:** follow source, claim, event, contradiction and derivation links with bounded fan-out.
5. **Exact reranking:** recompute full-vector similarity only for the bounded candidate set; apply freshness and source-lineage features as retrieval signals, not truth scores.
6. **Epistemic verification:** evaluate support, contradictions, independent source families, lifecycle and time semantics. Unknown and contested outputs remain explicit.

This is a retrieval cascade, not a serial pipeline that must invoke every component. A value-of-computation router should skip stages when exact lookup already resolves the query or escalate when uncertainty remains.

### Required scale ablation

Add arms for exact full-scan HDC, LSH/ANN HDC candidate generation, lexical-only, typed-graph-only and the hybrid cascade. At 1k / 10k / 100k / 1M records, report:

- candidate recall@10 and evidence recall@10 against the exact-scan oracle;
- strict answer accuracy and source-attribution accuracy after the same verifier;
- p50/p95/p99 latency, index build/update/delete time and concurrent query throughput;
- bytes read, index memory, persistent storage per record and CPU/GPU utilization;
- performance under distribution shift, vector dimension mismatch, corrupted/non-finite entries and high near-neighbour density.

**Scale gate:** target at least 98% candidate recall@10 and p95 indexed retrieval below 100 ms at 100k records on a declared machine, while preserving STEM contract correctness. At 1M records, publish the Pareto frontier rather than silently weakening recall or evidence checks. ANN/LSH is not an assertion of truth; every returned claim must still pass evidence and temporal qualification.

The new semantic-memory input hardening rejects dimension mismatches and non-finite values. It intentionally does not introduce an ANN dependency or alter the existing ring-buffer API.
