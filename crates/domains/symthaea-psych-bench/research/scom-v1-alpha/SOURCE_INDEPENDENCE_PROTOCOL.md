# Source independence and confidence-inflation protocol

**Version:** 0.1 synthetic counterfactual suite  
**Status:** benchmark hypothesis, not a calibration result

## Motivation

The reviewed public Symthaea `SocialCoherence::observe_agent` path increases a mental model's confidence by `0.05` per observation up to `0.95`, without receiving an observation ID, source ID or provenance root. Whether this causes errors in real agent operation depends on how observations are generated and correlated; the source-level heuristic alone does not establish observed miscalibration.

A direct adversarial case is one source making a claim, followed by copies, paraphrases, embeddings and repeated reports by several agents. Counting these as independent evidence can inflate confidence without adding new information.

## Executable probe

`source_independence.py` provides a conservative sidecar. Observations carry proposition, subject, source ID, lineage root, stance, sequence and optional validity horizon. Same-root reports count as one lineage cluster. Support and refutation from different roots remain `CONFLICT`. Conflicting reports within one root are identified. Missing lineage yields `INDETERMINATE`; stale and future evidence is excluded from the active view.

**No probability is emitted** until an independently fitted, held-out calibrator is supplied. Distinct roots do not automatically imply independent evidence: a later dependency graph must represent common upstream sources, incentives and correlated collection processes.

## Counterfactual

The legacy heuristic is reproduced as `min(0.95, 0.1 + 0.05 × observation_count)`. One source copied 20 times reaches the 0.95 cap. The source-aware sidecar still sees one declared lineage root and leaves calibrated probability unset.

This demonstrates mechanical confidence inflation under duplicated inputs, not observed model miscalibration or empirical superiority.

## Benchmark families

Exact duplicates; paraphrase copies; embedding/summary copies; source laundering; Sybil reports; correlated publishers; stale evidence; conflicting sources; correction/retraction visibility; and identity collisions.

## Metrics and promotion

Report raw observations, unique source IDs, lineage roots, unresolved lineage, active/stale counts, within-root conflict, cross-root conflict and confidence change under each counterfactual. Model probabilities require Brier/log scores, ECE with uncertainty, reliability diagrams and risk–coverage on a held-out set.

Promote only if duplicates do not increase independent-evidence mass, missing lineage blocks high-confidence claims, independent conflicts remain explicit, and held-out calibration beats the frozen baseline under paired uncertainty. No production confidence logic changes before Rust tests and ablations run in the actual Symthaea environment.
