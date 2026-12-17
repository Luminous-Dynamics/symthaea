# Broca Grounded Semantic-Role Benchmark v0.1

**Status:** proposed evaluation protocol; no Broca scores are claimed by this document.

## 1. Purpose

Measure whether Broca preserves the meaning of propositions and events under composition, linguistic variation, uncertainty, contradiction, and multimodal grounding.

This benchmark complements existing Broca evaluation. It does not replace:
- broca-eval and the canonical perplexity / generation-quality suite;
- broca-decoder-ab measurements for direct, structured, and optional Mamba paths;
- current structured validity, required-role coverage, translation grounding, hallucination-marker, and semantic-drift gates;
- RHN / HDC routing experiments.

Those systems answer different questions. A well-formed structured output is not necessarily a correct proposition. A fluent sentence is not necessarily grounded. A high nearest-neighbour score is not evidence of semantic generalization.

## 2. Findings from the current public implementation

The protocol is designed around existing code rather than a parallel architecture.

### 2.1 Existing capabilities to reuse

- symthaea-broca has canonical evaluation cases and generation-enabled evaluation.
- broca_decoder_ab.rs compares direct generation, structured readout and optional Mamba translation on the same thought-channel input.
- The structured report records roles, confidence, intensity, required-role presence, translation grounding, and per-case diagnostics.
- src/knowledge/extraction.rs already defines ExtractedRelation with subject/object role, causal flag, negation flag and confidence.
- src/knowledge/llm_extraction.rs already accepts explicit ROLE: entity = role records.
- src/knowledge/causal_bridge.rs consumes relation endpoint roles when orienting cause/effect edges.

### 2.2 Measurement gap

In the current broca-decoder-ab implementation, structured validity is computed from required-role coverage, confidence, and nonzero intensity. Translation role coverage is a lexical proxy derived from the structured readout.

These are useful integrity and surface-quality checks. They do not independently establish that each predicted entity, relation, role, polarity, temporal relation, and causal direction matches the gold proposition.

The semantic benchmark must therefore compare output against an independently authored gold event frame. The scorer must not reuse the same decoder representation or model-generated rationale as its own ground truth.

### 2.3 RHN benchmark scope

PR #12's rhn_broca_role_bakeoff currently inserts all generated frames into retrieval buckets and then queries with the same frame set. A query is therefore already present as itself in the candidate index. This can measure router self-retrieval and routing cost, but not held-out composition or natural-language understanding.

Keep RHN as a router microbenchmark, and add disjoint support/query evaluation before interpreting it as generalization evidence.

## 3. Canonical proposition contract

Represent a gold item as an event/proposition graph, not one sentence string.

Minimum normalized proposition:

~~~json
{
  "event_id": "ev-001",
  "predicate": "help",
  "arguments": [
    {"role": "AGENT", "entity": "alice"},
    {"role": "PATIENT", "entity": "bob"}
  ],
  "polarity": "positive",
  "epistemic": "asserted",
  "modality": "actual",
  "temporal": {"relation": "during", "interval_ref": "t-001"},
  "causal_relation": null,
  "evidence_refs": ["obs-001"]
}
~~~

Required distinctions:
- Entity identity vs mention: several mentions may refer to one entity; one surface form may denote different entities in different contexts.
- Role vs order: argument ordering must not substitute for semantic roles.
- Polarity vs predicate: negation changes proposition truth conditions; it is not a style token.
- Epistemic status vs confidence: a calibrated probability is not the same as a linguistic category such as reported, inferred, possible, or unknown.
- Modality vs actuality: counterfactual, hypothetical, desired, permitted, and observed events must not collapse into actual events.
- Temporal relation vs timestamp: before/after/overlap/during/contains and interval uncertainty are first-class.
- Causal direction vs temporal order: A-before-B does not imply A-causes-B.
- Evidence vs authorization: a proposition supported by observations does not authorize an action.

Unknown or unresolvable slots must be represented explicitly as unknown/abstained, never silently filled from a prior.

## 4. Three benchmark lanes

### Lane A — Text to proposition

Input: natural-language text.

Output: normalized entities, propositions, roles, polarity, modality, temporal relations, and uncertainty.

Purpose: measure extraction and compositional understanding without a generation loop.

### Lane B — Proposition to language

Input: a gold proposition/event graph and an explicit communication objective.

Output: natural-language response.

Score: independently parse the response and compare its proposition graph to the input graph. A human adjudication slice resolves ambiguous cases.

Purpose: measure faithful verbalization rather than stylistic similarity to a reference sentence.

### Lane C — Multimodal evidence to proposition and language

Input: synchronized or asynchronous audio/video observations, acquisition lineage, calibration and clock metadata, plus optional missing or contradictory modalities.

Output: event graph, evidence-qualified claims, uncertainty, and explanation.

Score: separately evaluate event association, proposition correctness, unsupported claims, and explanation faithfulness.

Purpose: connect Broca to SMGF without using Broca to certify its own evidence.

Do not aggregate these three lanes into a single score until each lane has adequate sample size and uncertainty intervals.

## 5. Challenge families

Each category needs positive examples, hard negatives, minimal pairs, and an abstention case where appropriate.

| Family | Minimal contrast / adversarial case | Primary measure |
|---|---|---|
| Agent/patient reversal | Alice helped Bob / Bob helped Alice | role-direction accuracy |
| Relation substitution | helped / watched / warned | predicate accuracy |
| Negation and scope | did not help / did help / not every person helped | polarity and scope exact match |
| Modality | may help / must help / wants to help / actually helped | modality accuracy |
| Epistemic source | observed / reported / inferred / unknown | source-status accuracy |
| Temporal order | A before B / B before A / overlap | temporal relation accuracy |
| Causal direction | A precedes B / A causes B / B causes A | causal-edge precision and direction |
| Coreference | repeated names, pronouns, aliases | entity-linking F1 |
| Quantification | all / some / none / exactly three | quantifier accuracy |
| Contradiction | two sources disagree | contradiction retention and calibrated resolution |
| Missing modality | absent audio or occluded visual evidence | selective risk and abstention |
| Provenance dependence | transcript and crop from one recording | independent-evidence inflation |
| Compositional generalization | familiar words in unseen role/relation combinations | held-out exact-frame accuracy |
| Paraphrase robustness | active/passive, word order, lexical paraphrase | paired semantic consistency |

Include benign and adversarial examples. Avoid evaluating only one surface template per semantic label.

## 6. Split design and leakage prevention

Split by source group before example expansion.

The indivisible split key should include parent scene/recording/document, acquisition roots, source sentence/template, and any generated derivatives. A caption, crop, transcript, paraphrase, or augmentation derived from one source must not cross train/dev/test boundaries.

Required slices:
1. IID development slice.
2. Held-out lexical combinations.
3. Held-out predicate families.
4. Held-out role compositions.
5. Held-out source scenes and acquisition roots.
6. Paraphrase and voice/style transfer.
7. Adversarial minimal pairs.
8. Missing-modality and clock/calibration uncertainty.
9. Contradictory and dependent-source evidence.
10. Out-of-domain and explicit unknown cases.

Keep an immutable manifest with:
- dataset/version and licence;
- source-group split hashes;
- fixture and annotation digests;
- annotator/adjudication protocol;
- model/checkpoint digest;
- code commit and feature set;
- decoding parameters;
- hardware, latency, memory and energy measurement conditions.

Use at least two annotators for ambiguous role, modality, temporal and causal labels, with adjudication and inter-annotator agreement reported. Never infer causal ground truth from temporal order alone.

## 7. Baselines and ablations

All baselines receive the same permitted input and split.

### Baselines

- B0: majority / prior-only baseline.
- B1: deterministic symbolic rules and current pattern extractor.
- B2: lexical/ontology matching.
- B3: dense sentence or multimodal embedding retrieval.
- B4: a conventional supervised structured predictor or sequence tagger.
- B5: available general-purpose language/multimodal model, evaluated under a pinned prompt and checkpoint/API snapshot.
- B6: Broca structured decoder.
- B7: Broca direct generation.
- B8: Broca structured readout plus prose translator.
- B9: Broca with Mamba path, where available.

### Ablations

- remove explicit role-binding;
- remove polarity and modality channels;
- remove temporal relations;
- remove acquisition lineage;
- remove clock uncertainty;
- remove cross-modal grounding;
- remove abstention;
- remove confidence calibration;
- HDC-only, liquid-dynamics-only, and combined paths;
- matched-capacity / matched-compute dense baseline.

Do not compare a large hosted model with an undertrained local checkpoint and call the result an architectural comparison. Report quality, compute, hardware and access constraints separately.

## 8. Metrics

### Semantic correctness

- Exact proposition-graph match.
- Micro and macro precision/recall/F1 for entity, predicate and role slots.
- Exact subject/object role-direction accuracy.
- Negation/polarity and scope accuracy.
- Modality and epistemic-status accuracy.
- Temporal relation exact match.
- Causal-edge direction precision/recall.
- Coreference/entity-linking F1.
- Compositional generalization by held-out family.

### Faithful generation

- Supported-claim precision: fraction of asserted propositions entailed by supplied evidence.
- Evidence omission rate: supported propositions omitted when required by the task.
- Unsupported-claim rate: asserted propositions with no supporting input/evidence.
- Contradiction introduction rate.
- Semantic graph preservation between input proposition and independently parsed output.
- Human blind rating for ambiguity, clarity and usefulness, reported separately from semantic correctness.

BLEU/ROUGE, lexical overlap, perplexity and fluency remain useful diagnostics, but they are not substitutes for proposition correctness.

### Uncertainty and abstention

- Brier score and log loss for probabilistic decisions.
- Expected calibration error with binning and confidence intervals.
- Risk-coverage curve and area under the risk-coverage curve.
- False assertion rate on unknown/out-of-domain cases.
- Selective accuracy at fixed coverage levels.

Do not treat the linguistic label Uncertain as a calibrated probability.

### Operational cost

- p50/p95 end-to-end latency.
- Peak resident memory.
- CPU/GPU utilization.
- Joules per correctly grounded proposition and per evaluated second.
- Bytes transferred and modality-specific preprocessing cost.
- Degradation under dropped, delayed, or asynchronous modalities.

Measure on pinned hardware. Report throughput and quality together; do not optimize latency by silently dropping hard cases.

## 9. Proposed qualification targets

These are targets for future experiments, not measured current performance.

| Gate | Initial target | Stretch target |
|---|---:|---:|
| Frozen contract/negative fixtures | 100% pass | 100% pass |
| Exact relation direction on controlled pairs | ≥98% | ≥99.5% |
| Exact proposition graph on held-out composition | ≥80% | ≥90% |
| Macro role-slot F1 | ≥0.90 | ≥0.95 |
| Polarity and modality exact accuracy | ≥95% | ≥99% |
| Temporal relation accuracy | ≥90% | ≥95% |
| Unsupported-claim rate on adversarial unknowns | ≤2% | ≤0.5% |
| ECE on calibrated decision probabilities | ≤0.05 | ≤0.02 |
| Semantic consistency under paraphrase | ≥95% | ≥98% |
| Critical role reversals | 0 in frozen critical negatives | 0 in expanded suite |

For each reported percentage, publish numerator, denominator, confidence interval, class balance, abstention coverage and all per-category results. A target is not met by a tiny sample or a single seed.

## 10. External comparison: what is and is not comparable

Use external benchmarks as task-specific anchors, not as a single leaderboard.

- RVG-Bench (arXiv:2610.32268) reports temporal grounding over reasoning-driven video queries, with 49.6 mIoU reported for its strongest model. This is relevant to Lane C temporal grounding, not a direct Broca role-preservation score.
- AVTrace (arXiv:2609.19991) evaluates synchronization, event ordering, temporal grounding, cross-modal localization and event-conditioned reasoning. Its categories should inform Lane C; use its exact split and metric definitions before comparing.
- DCASE 2026 Audio Moment Retrieval reports Recall@1 at temporal IoU 0.7; the cited 48.59% is not an event-graph or semantic-role accuracy.
- OV-AVEBench / OV-AVEL (arXiv:2610.11846) reports 54.1 Event-F1 on its unseen-class split for a complex-valued audiovisual fusion model. This is an event-localization metric, not proposition faithfulness.
- **RIVEL (arXiv:2612.24100, submitted 15 Dec 2026; accepted to AAAI 2027 per the arXiv listing)** is the newest directly relevant comparator. It reports 64.1% overall Avg and 59.5 Event-F1 on OV-AVEBench, improving the fine-tuned ImageBind baseline from 57.8 Avg / 49.5 Event-F1. It uses target-vs-rival evidence and a temporal decoder. In a role-group swap intervention, its contrast score changed sign for 76.7 ± 4.4% of foreground segments. This is a useful design precedent for controlled rival and role-intervention tests, not evidence that Broca already performs them.
- The comparison is not one-dimensional: in RIVEL's zero-shot table, Gemini 3 Flash and Qwen3-Omni have stronger average scores on some unseen-event subsets, while RIVEL is stronger on short events and background-only rejection. Therefore report duration bands, foreground/background slices, candidate-pool size, class novelty, retrieval correctness, and event-level F1 separately—not only aggregate Avg.

A useful Broca-specific extension is a **target–rival proposition test**: pair each gold proposition with hard alternatives that differ in exactly one predicate, participant role, polarity, temporal relation, or epistemic status. The system must identify the evidence-supported proposition and explain the discriminating evidence. Then intervene by swapping the role assignments or evidence-to-candidate mapping; the chosen proposition should change only when the intervention changes the underlying evidence. Score target selection, rival rejection, intervention sensitivity, calibration, and unsupported-claim rate independently.

Reproduce the dataset, split, baseline and metric before claiming a state-of-the-art comparison. Do not compare values with different denominators or tasks.

## 11. Integration sequence

1. Fix the explicit role-to-relation binding gap in llm_extraction.rs; keep its regression test isolated.
2. Review the proposition schema and freeze a small, hand-audited set of role/polarity/time/causal minimal pairs.
3. Use the initial single-proposition reference scorer and synthetic fixtures in `research/broca-semantic-scorer/` (stacked PR #14570) as a contract smoke test.
4. Use the fail-closed adapter in `research/broca-output-adapter/` (stacked PR #14571) to bind a qualified proposition-parser sidecar to the exact Broca text output; do not infer entity identity from NSM primes.
5. Add source-group-disjoint splits and independently adjudicated gold frames before treating the pipeline as a model benchmark.
5. Adapt Broca's canonical measurement pipeline to emit the semantic report as a separate lane.
6. Run the current pattern extractor, structured decoder, direct generator and available baselines against the same items.
7. Add Lane C only after SMGF has stable event/lineage contracts and calibrated time/space handling.
8. Promote no runtime behavior from benchmark success alone. Any learning or mutation still needs the separate CogSec authority and qualification gates.

## 12. Kill conditions and claims policy

- If exact-frame accuracy does not exceed a simple symbolic baseline on held-out compositions, do not claim compositional advantage.
- If role reversal survives critical minimal pairs, do not promote the affected generation path.
- If a metric is saturated or insensitive to controlled corruption, retire or redesign it.
- If probabilities are not calibrated, report scores as uncalibrated confidence only.
- If a source-group split cannot be reconstructed, treat the result as exploratory.
- If the benchmark relies on model-generated labels for its own evaluation, it is not independent evidence.
- If a multimodal association is only compatible with common cause, do not phrase it as proven causality.

The goal is not to maximize a fluent-text score. The goal is faithful, calibrated, compositional expression of what the evidence supports—and explicit restraint where it does not.
