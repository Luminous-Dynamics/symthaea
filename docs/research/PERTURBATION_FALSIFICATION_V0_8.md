# Perturbation falsification v0.8: research programme

## Paradigm shifts

1. **From reconstruction to perturbation-effect falsification.** Good absolute expression fit does not prove that a model captures the intervention's effect. Score held-out deltas, response distributions, combinations and transfer separately.
2. **From binary sign to neutral-aware effects.** Use negative / neutral / positive classes with thresholds estimated only from control-vs-control pseudo-contrasts or fixed before evaluation.
3. **From absolute score to honest-baseline skill.** Compare against no-op and assay positive controls. Positive no-op-relative skill means the model improves over zero-effect prediction; it is not a calibrated biological effect.
4. **From shared to independent controls.** Reusing the same noisy control population in true and predicted deltas can inflate correlation. Use split controls and replicate-aware audits.
5. **From mean accuracy to distribution fidelity.** Measure variance compression, heterogeneity, rare-state response and calibration independently of mean-expression fit.
6. **From random splits to declared transfer tasks.** Separate unseen perturbations, unseen pairs with seen components, unseen cell types, donors and batches.
7. **From leaderboard score to decision value.** Evaluate downstream intervention choice only with explicit cost, constraints, uncertainty and independent outcome validation.

## Current external evidence

- **PerturbArena** compares 13 methods/baselines across 25 datasets and three tasks (unseen perturbations, combinations and cell-type transfer), using 24 metrics. It finds task and effect-size dependence; no single result should be treated as a universal field ranking. DOI: 10.1126/sciadv.aed3414.
- **Nicol et al. (bioRxiv, 12 May 2026)** show that shared-control references can inflate perturbation delta correlations; this is a preprint, not yet peer reviewed. DOI: 10.64898/2026.05.07.723486.
- **Miller et al. (Nature Biotechnology, 1 Oct 2026)** propose positive-control calibration and Dynamic Range Fraction (DRF), and show that common metrics can fail to distinguish informative from uninformative predictors. DOI: 10.1038/s41587-026-03307-w.
- **TF-activity benchmark (Briefings in Bioinformatics, 2026)** evaluates 17 Perturb-seq datasets, 174 perturbations and 135 TFs; metaTF performs best overall in that study, with pySCENIC and decoupleR useful comparators. DOI: 10.1093/bib/bbag513.
- **DynaVelo (Nature Biotechnology, 2026)** links dynamic multiomic modelling to in-silico perturbation and in-vivo rescue validation in a B-cell model. DOI: 10.1038/s41587-026-03348-1.

These are adjacent evidence tracks, not direct head-to-head results for GeneGameBench. The Boolean-network simulator work remains distinct from single-cell foundation-model prediction.

## Proposed benchmark gates

| Dimension | Gate |
|---|---|
| Data provenance | Dataset release, SHA, genome build, gene universe, preprocessing and split manifests pinned |
| Split leakage | Zero required sample/donor/replicate/perturbation overlap |
| Direction | Three-class balanced accuracy and macro-F1; no-op reported |
| Baseline skill | Positive lower 95% CI on a prespecified primary endpoint before claiming improvement over no-op |
| Neutral class | Thresholds from control-only nulls; sensitivity analysis at 90/95/99% |
| Control independence | Separate control populations; require biological replicate separation for confirmatory claims where design allows |
| Distribution | Variance ratio, under-dispersion fraction and a distribution-distance metric |
| Combination | Non-additive residual delta_AB - delta_A - delta_B |
| Calibration | Reproduce published positive-control construction and DRF protocol before calibrated-superiority claims |
| SOTA claim | Paired, preregistered comparison; same data/information/tuning/compute budgets; independent replication |

The above are proposed gates, not accepted universal standards or results already achieved.

## What counts as better than SOTA

A defensible improvement must be demonstrated in at least one declared dimension: held-out perturbation response, transfer to unseen cell types/donors, causal mechanism prediction, downstream decision regret, or independent reproducibility. Report heterogeneity and confidence intervals at the biological replicate / perturbation-condition level, not by treating genes or cells as independent replicates.

## Evidence boundary

Current work includes unit-tested metrics and a summary-table audit only. It has not rerun raw AnnData, implemented the calibration paper's interpolated-duplicate positive-control generator, benchmarked every external method, run a wet-lab experiment or established therapeutic efficacy. The DRF equation is implemented for supplied scores; this is not full metric-calibration reproduction.


## Cluster-level statistical uncertainty

The package includes `paired_cluster_bootstrap`. It estimates a paired mean
score difference and percentile interval by resampling independent evaluation
units after within-unit aggregation (for example, donor or biological replicate).
It requires unique unit IDs and rejects repeated gene/cell rows from the same unit.
Its fraction of bootstrap means above zero is descriptive, not a p-value.

For confirmatory studies, define the experimental unit before scoring, preserve
donor/replicate nesting, pair methods on the same units, preregister endpoints,
and report the number of independent units and bootstrap seed/resample count.
