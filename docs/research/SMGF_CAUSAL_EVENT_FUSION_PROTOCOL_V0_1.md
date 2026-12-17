# SMGF-CEF-001 — Causal, lineage-aware event fusion benchmark (v0.1)

**Status:** Research protocol / draft. No production behavior changes.  
**Owner:** Symthaea / SMGF research  
**Purpose:** Determine when multimodal observations should be fused, kept separate, or treated as contradictory, while preserving source lineage, clock uncertainty, calibration state, and decision-time evidence.

## 1. Research thesis

Multimodal fusion should not assume that co-occurring modalities share a common cause. Fusion is a hypothesis that must earn support.

A camera, microphone, IMU, chemical sensor, transcript, and model-generated caption may refer to the same physical event, different events, or a causal chain. Spatial/temporal proximity alone does not establish identity or causal coupling. Derived artifacts must inherit acquisition lineage and must not be counted as independent corroboration.

This protocol combines:
- event-centric evidence graphs (observation != event != entity);
- Bayesian common-cause / causal-inference gating;
- explicit source-lineage and duplicate-dependence controls;
- clock-transform uncertainty and calibration validity;
- selective prediction, abstention, and active-observation value;
- edge-compute and communication-cost accounting.

## 2. Falsifiable hypotheses

**H1 — Conditional fusion:** A common-cause gate improves event localization/classification over unconditional fusion when modalities are sometimes unrelated, delayed, occluded, or adversarially mismatched.

**H2 — Lineage-aware evidence:** Explicit acquisition lineage reduces false corroboration and overconfidence when multiple derived artifacts originate from one acquisition.

**H3 — Clock-aware fusion:** Propagating clock-offset/drift uncertainty improves event association under asynchronous sensors compared with point-estimate timestamp alignment.

**H4 — Selective perception:** A calibrated abstain / request-more-evidence policy improves risk-coverage and reduces unnecessary sensor/model work at a fixed error budget.

**H5 — HDC contribution:** HDC/CfC event-state representations improve at least one of compositional generalization, memory/energy cost, continual adaptation, or robustness over matched conventional baselines. No advantage is presumed.

## 3. Typed conceptual model

Keep these identities distinct:
- `AcquisitionId`: immutable physical/logical capture root.
- `ArtifactId`: derived item (crop, transcript, embedding, segmentation, summary).
- `ObservationId`: typed claim about a measured feature, tied to acquisition/artifact lineage.
- `EventHypothesisId`: proposed event identity with temporal/spatial extent and uncertainty.
- `EntityHypothesisId`: proposed persistent source/object identity.
- `ClockDomainId` and `ClockTransformId`: sensor clock domain and versioned transform.
- `CalibrationId`: instrument, measurand, method, valid interval, and uncertainty.
- `EvidenceRelation`: supports, contradicts, derived-from, temporally-overlaps, causally-precedes, same-candidate-event, or independent-of.

Every derived artifact retains its root acquisition set. Independence is never inferred from distinct filenames, model calls, or modality labels.

## 4. Benchmark tracks

### T1 — Common-cause discrimination
Cases: same source, correlated distinct sources, unrelated coincident events, off-screen source, delayed response, reflection/echo, occlusion, and modality-specific false positives.

Metrics: event mAP / F1, localization error, common-cause Brier score, calibration error, false-fusion rate, missed-fusion rate.

### T2 — Temporal grounding and clock uncertainty
Cases: offset, drift, jitter, variable sample rate, dropped packets, clock reset, unknown clock relation, and overlapping event intervals.

Metrics: Recall@1 at temporal IoU 0.5/0.7, mAP, boundary error, association accuracy, calibration under timing uncertainty.

### T3 — Lineage and duplicate evidence
Cases: transcript + source audio, multiple crops from one video, repeated model captions, mirrored/re-encoded files, independent sensors, and partially shared acquisition roots.

Metrics: duplicate-inflation rate, effective independent-source count error, confidence delta under duplicate injection, lineage completeness.

### T4 — Contradiction and missing modalities
Cases: camera says present / microphone says absent; sensor failure; stale calibration; adversarial modality; one modality unavailable; modality quality shift.

Metrics: selective risk, risk-coverage AUC, abstention quality, contradiction preservation, worst-group performance.

### T5 — Active observation
Actions: request another camera view, increase audio resolution, sample a chemical/tactile sensor, wait for another observation, or abstain.

Metrics: error at fixed acquisition budget, information gain per joule, verified-event yield per second, action regret, unauthorized-action rate (must be zero).

### T6 — Edge efficiency
Measure encoder + transport + fusion + memory cost, not just neural forward-pass FLOPs.

Metrics: p50/p95/p99 latency, joules per verified event, bytes transferred, peak RAM/VRAM, dropped-event rate under burst load, thermal throttling, recovery after sensor loss.

### T7 — Competing hypotheses and background/none rejection
Maintain an explicit candidate set rather than forcing every observation to select the nearest event label. The candidate set must include a target hypothesis, plausible rivals, and a background/none option. Rank candidates using eligible evidence while keeping source-dependence groups separate; abstain when no candidate has sufficient margin or no eligible evidence remains.

Metrics: top-1 candidate accuracy; target-versus-rival margin; role-swap intervention sensitivity; false-foreground rate on background-only examples; background/none precision and recall; abstention risk/coverage; candidate-pool sensitivity; retrieval error versus conditional localization error. Report candidate-set size and class novelty for every slice.

The target–rival contrast is a diagnostic score, not a probability. Its sign must be measured against a preregistered target/rival pair and must change under a controlled evidence-role swap. Do not compute the contrast against whichever hypothesis already won, which would make a positive margin tautological.

## 5. Required baselines

B0 — single best modality (per task).  
B1 — late score averaging / fixed weighted fusion.  
B2 — concatenation + matched-capacity MLP/temporal model.  
B3 — frozen pretrained audio-visual embedding model + temporal head.  
B4 — Bayesian common-cause / precision-weighted causal fusion gate.  
B5 — event graph + lineage-aware evidence accounting without HDC.  
B6 — HDC-only and HDC + CfC/LTC event-state variants.  
B7 — proposed full SMGF pipeline (causal gate + lineage + clock uncertainty + selective active sensing).

All learned baselines must receive matched train/validation/test data, comparable tuning budgets, and disclosed pretrained-data overlap. Report parameter count and training/inference compute.

## 6. Evaluation protocol and anti-leakage

- Split by recording session, physical site, device, source identity, operator, and time block as appropriate; never randomize adjacent frames/crops across splits.
- Include unseen event compositions and held-out source/device domains.
- Keep benchmark truth inaccessible to the inference API.
- Freeze dataset manifests, source licenses, annotation version, code revision, model hashes, and evaluation script hashes.
- Run at least 5 independent seeds for learned systems where feasible; report paired bootstrap confidence intervals and per-query significance with FDR correction for multiple comparisons.
- Publish per-slice results, not only aggregate scores.
- Separate in-domain, cross-domain, missing-modality, corrupted-modality, and adversarial-mismatch results.
- A queued, skipped, or startup-failed CI job is not a pass.

## 7. External reference points (not directly comparable without protocol alignment)

1. DCASE 2026 Task 6, Audio Moment Retrieval: official primary metric Recall@1 at temporal IoU 0.7. Its reported top systems reached 48.59%; the development baseline was 13.56%. These are challenge results and must not be mixed with unrelated splits.
   - https://dcase.community/challenge2026/task-audio-moment-retrieval-from-long-audio
   - https://dcase.community/documents/workshop2026/proceedings/DCASE2026Workshop_Munakata_72.pdf
2. RVG-Bench (2026): reasoning-driven audio-visual temporal grounding, 1,255 videos / 1,890 query-interval pairs / eight reasoning types; strongest reported model 49.6 mIoU in the paper's evaluation.
   - https://arxiv.org/abs/2610.32268
3. AVTrace (2026): audio-visual temporal reasoning diagnostics spanning onset/span grounding, synchronization, next-step prediction, cross-modal localization, chain parsing, and event-conditioned comprehension.
   - https://arxiv.org/abs/2609.19991
4. Bayesian causal audiovisual fusion (2026): argues and demonstrates that unconditional fusion can worsen localization when modalities do not share a common cause; supports testing a learned/estimated common-cause gate.
   - https://arxiv.org/abs/2609.36441
5. RIVEL (arXiv:2612.24100, 15 Dec 2026; accepted to AAAI 2027 per the listing): target-rival contrast for open-vocabulary audiovisual event localization. It reports 64.1% Avg and 59.5 Event-F1 on OV-AVEBench, versus 57.8 Avg / 49.5 Event-F1 for a fine-tuned ImageBind baseline. A role-group intervention flips the target-rival contrast sign on 76.7 ± 4.4% of foreground segments. Zero-shot omni-model results vary by slice: some models are stronger on longer unseen events, while RIVEL is stronger on short events and background-only discrimination. This suggests an SMGF extension: keep explicit competing event hypotheses and evaluate target-vs-rival discrimination, candidate-pool sensitivity, false foreground, event duration, and background/none rejection separately. RIVEL is a localization comparator; its Avg / Event-F1 are not common-cause calibration metrics.
   - https://arxiv.org/abs/2612.24100
6. Event-based sensor fusion review (2026): highlights asynchronous clocks, event-rate shifts, missing-modality robustness, communication/memory costs, and the risk of losing event-driven benefits by densifying streams.
   - https://iopscience.iop.org/article/10.1088/2634-4386/ae7f47

Do not claim superiority from a cross-benchmark comparison. Reproduce an external protocol first, then add SMGF-specific stress tests.

## 8. Initial target ladder (provisional)

**Correctness gates**
- 100% pass on deterministic contract and negative-control fixtures.
- 100% lineage references resolve; zero cycles in derivation graph.
- Zero duplicate confidence inflation beyond a preregistered tolerance.
- Zero unauthorized active-sensing actions.
- Unknown/expired calibration cannot increase evidence weight.

**Research targets (not achieved results)**
- At least +3 absolute points event F1 or Recall@1@0.7 over the strongest matched fusion baseline on the preregistered primary split, with paired 95% CI excluding zero.
- At least 20% fewer acquisition/compute joules at matched selective risk.
- No more than 1 absolute point degradation under irrelevant-modality injection compared with the best unimodal baseline.
- ECE <= 0.05 on the primary calibrated evaluation, plus risk-coverage curves.
- HDC/CfC must demonstrate a measured advantage on at least one preregistered axis; otherwise retain it only where it provides a justified systems benefit.

Targets may be revised only before test-set access, with a recorded rationale.

## 9. Ablations

A1 remove common-cause gate.  
A2 remove lineage/dependency tracking.  
A3 collapse clock uncertainty to point timestamps.  
A4 remove calibration validity checks.  
A5 replace event graph with flat concatenation.  
A6 replace HDC with matched dense embeddings.  
A7 disable active sensing.  
A8 disable confidence calibration.  
A9 remove each modality in turn and inject unrelated/adversarial modalities.

## 10. Integration boundaries

- Symthaea: cognitive state, HDC/CfC encoders, active-inference proposal generation; it does not self-authorize sensor access or privileged mutation.
- Broca: language interface and semantic parsing; generated text is a derived artifact, never independent evidence.
- Sol-Atlas: coordinate frames, spatial geometry, georegistration and uncertainty.
- Symtropy: simulation and counterfactuals; simulated outputs remain distinct from measured observations.
- Mycelix: identity, authority, consent, provenance policy and authorization receipts.
- SMGF: typed sensor evidence, temporal alignment, event association, contradiction accounting, and quality-aware fusion.

The benchmark should initially be a standalone offline crate / fixture corpus. Do not add live sensor clients, web fetching, network permissions, production service wiring, or autonomous mutation in this PR.

## 11. Exit criteria

This protocol is ready for implementation only after:
1. canonical Symthaea type/owner audit identifies existing contracts to reuse;
2. benchmark schemas and fixtures have deterministic validators;
3. at least B0–B5 execute on the same frozen fixtures;
4. source lineage and clock perturbation negative controls pass;
5. background/none rejection, target–rival role swaps, and candidate-pool stress controls pass;
6. an independent reviewer confirms split hygiene and metric correctness;
7. Rust tests and exact-head CI pass.

**Non-claims:** This protocol does not prove consciousness, general world understanding, physical causality from correlation alone, safety of arbitrary sensor actions, or superiority over commercial multimodal foundation models.
