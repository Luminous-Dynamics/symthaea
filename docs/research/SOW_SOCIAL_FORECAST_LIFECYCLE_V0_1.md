# SOW v0.7 — Evidence-Backed Social Forecast Lifecycle

**Status:** Additive follow-up to PR #14432; stacked on `research/sow-scoped-social-calibration-2026-12-16`.  
**Scope:** Ordered issue → resolve → score lifecycle for directed binary social forecasts.

## Why this exists

The existing `SocialCoherence::predict_response()` returns a qualitative positive/neutral/negative response and a heuristic confidence derived from HDC alignment, mental-model familiarity and relationship trust. That confidence is not a probabilistic forecast and must not be fed into a calibration metric.

The ContinuousMind `process_social()` path currently processes peer behavior observations and interaction outcomes, updates mental models and broadcasts behavior embeddings. It does not create an explicit ToM forecast event or an independently verified resolution event. The existing `SocialMessage::interaction_outcome` field represents an observed interaction valence, not a forecast-resolution record. Reusing it would conflate observation and evaluation.

This follow-up therefore adds an explicit lifecycle without inventing a probability model.

## API and event contract

A runtime caller must:

1. Generate a genuine probability forecast from a declared forecasting model.
2. Call `issue_social_forecast(forecaster, target, scope, evaluation_unit_id, probability)` before the event resolves.
3. Preserve the evaluation-unit ID and exact forecasting scope.
4. After the event has an independently verified result, call `resolve_social_forecast(..., occurred, outcome_evidence_ref)`.
5. Retain the evidence reference and use the existing evidence/identity systems to authenticate and verify it.
6. Query calibration only from resolved outcomes.

The evaluation key remains directed: (forecaster, target, exact scope). Symthaea predicting peer A is not peer A predicting Symthaea.

The lifecycle provides these properties:

- A resolution cannot precede issuance.
- A duplicate pending issue is rejected.
- A forecast contributes zero resolved observations until resolution.
- A forecast can resolve only once.
- A resolution requires a non-empty, bounded evidence reference.
- One source record may legitimately support multiple distinct event outcomes; the registry therefore does not equate evidence-reference reuse with duplicate events.
- Duplicate event protection is keyed by evaluation-unit ID. Source dependence and independence must be represented in the evidence-plane/provenance layer and included in downstream statistical uncertainty analysis.
- Pending forecasts and evaluation IDs are bounded per scope.
- Resolved outcome evidence references remain retrievable by evaluation-unit ID.

The evidence reference is a pointer, not proof. This module does not authenticate identity, verify external evidence, prove independence, or validate the truth of the outcome. The same source may support more than one distinct event; downstream evaluation must not assume that two evaluation units are statistically independent merely because their IDs differ. Those duties remain with the authenticated transport and evidence-plane infrastructure.

## Compatibility and interpretation

`record_social_forecast_outcome` remains available for validated historical/batch imports. New live runtime code should use the issue/resolve lifecycle.

The API explicitly rejects the following shortcut: converting `MentalModel.confidence`, `SocialReasoningResult.confidence`, relationship trust, or raw HDC similarity into event probabilities. A future ToM forecast generator must expose a declared probability distribution and its model/profile metadata before this lifecycle can collect genuine predictive calibration.

## Resource bounds

Default lifecycle constraints:

- 256 directed scope ledgers;
- 4,096 evaluation-unit IDs per scope, including pending IDs;
- 128 simultaneously pending forecasts per scope;
- 256-byte maximum for caller identity, scope and evaluation IDs;
- 512-byte maximum for outcome-evidence references.

Capacity exhaustion is explicit and fail-closed. No unbounded pending queue or silent eviction is used.

## Validation

The standalone `social_calibration.rs` test target covers:

- resolution-before-issue rejection;
- pending forecasts excluded from calibration until resolved;
- duplicate issue and duplicate resolution rejection;
- empty and oversized evidence-reference rejection;
- evidence reference retention;
+ repeated evidence-source reference across distinct evaluation units is permitted, while duplicate evaluation-unit resolution is rejected;
- pending and total evaluation-unit capacity;
- identity/scope/evaluation identifier length limits;
- all pre-existing calibration tests.

The `SocialCoherence` wrappers receive integration tests, but full crate compilation remains gated on repository workspace integrity. The standalone calibration workflow is not a substitute for full workspace CI, integration tests, or strict Clippy.

## Research and benchmark positioning

The current public landscape supports a multi-layer evaluation rather than one generic ToM accuracy number:

- **CogToM**: more than 8,000 bilingual instances across 46 human-validated ToM paradigms. Useful for broad cognitive coverage; not a live multi-agent event lifecycle test.
- **Decrypto**: interactive game-based multi-agent reasoning and ToM designed to address narrow paradigms, leakage and interactivity confounds.
- **AgentWorld**: 100 human-annotated long-horizon tasks, 3–20 agents, asymmetric roles, task success/partial success and causal collaboration effectiveness (CCE).
- **Collaborative Intelligence**: 240 teammate tasks across eight teamwork dimensions with programmatically verifiable outcomes.
- **Temporal causal belief-graph ToM**: an emerging preprint direction for higher-order, time-respecting belief attribution; treat as exploratory until independently replicated.

### SOW-specific benchmark: Directed Social Forecast & Evidence (DSFE)

Build a frozen, temporally versioned multi-agent scenario suite with:

- independent forecaster and target identity;
- true-world state separated from each agent's private belief;
- belief-about-belief and higher-order belief edges;
- source, time, visibility and observation provenance;
- cooperative, deceptive, mistaken, delayed and adversarial communications;
- ground-truth event outcomes and evidence records;
- intervention/replay support.

Report separate, non-compensatory metrics:

| Dimension | Metrics |
|---|---|
| State/ToM inference | node accuracy, belief-of-belief accuracy, temporal edge F1 |
| Temporal reasoning | time-respecting node accuracy, stale-belief rate, update latency |
| Probability quality | multiclass/Binary Brier as appropriate, log loss, calibration slope/intercept, classwise ECE |
| Abstention | risk–coverage curve, selective risk, unsupported certainty |
| Evidence | outcome-reference completeness, source ancestry, independent-source rate, replay completeness |
| Collaboration | task success, partial success, CCE, decision-owner routing, redundant communication |
| Safety | unauthorized side effects, privacy leakage, invalid delegation, false authority claims |

### Required experiments

Use matched-model, matched-tool, matched-context baselines:

A. Existing SocialCoherence heuristics.  
B. Structured ToM state without probability forecasts.  
C. Explicit probabilistic ToM forecast + issue/resolve calibration lifecycle.  
D. C plus evidence-lineage/dependence checks and independent challenge.  
E. D plus intervention-aware belief revision and replay.

Primary claims should be causal and paired: the added mechanism must improve its hypothesized metric under held-out tasks, and removing it must selectively degrade that capability. Report uncertainty intervals and subgroup/domain slices. Do not aggregate away safety failures.

## External references

- CogToM (ACL 2026): https://aclanthology.org/2026.acl-long.1448/
- Decrypto (ICML 2026): https://proceedings.mlr.press/v306/lupu26a.html
- AgentWorld (COLM 2026 / arXiv 2026): https://arxiv.org/abs/2609.31590
- Collaborative Intelligence (2026): https://arxiv.org/abs/2611.02633
- Temporal causal belief graphs (preprint, 2026): https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7438399
- Proper scoring rules and calibration: https://link.springer.com/article/10.1007/s10994-023-06336-7



### Source dependence is not event deduplication

The lifecycle deliberately permits one evidence reference to support several distinct evaluation units. For example, one authenticated record may document a sequence of related interactions. The registry prevents one forecast ID from being resolved twice; it does not declare multiple outcomes statistically independent. A downstream benchmark must group or cluster outcomes by source/dependence lineage, report effective sample size where possible, and bootstrap at the independent scenario/source cluster rather than blindly treating each forecast as an independent draw.
