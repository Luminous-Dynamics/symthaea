# PerturbArena direction-metric audit: no-op prevalence trap

**Audit date:** 17 December 2026. This is a source-level audit of public common-gene summary tables, not a rerun of any prediction model or raw single-cell data.

## Source tables and aggregation

Repository: https://github.com/LuyiTian/PerturbArena

| Task | Source file | Git blob SHA | Rows | Rows per model |
|---|---|---|---:|---:|
| Unseen perturbations | merged_Task1_Allgenes_common_data.csv | f01461946256a17298db2afead6995ad4abe306f | 7,236 | 804 |
| Combinations | merged_Task2_Allgenes_common_data.csv | 34005e75a500a273f2b7731dabd9fc96e0c9f101 | 1,350 | 135 |
| Cell-state transfer | merged_Task3_Allgenes_common_data.csv | 7c1ca0b8690823d231e85b720dfe65eed32baaae | 980 | 140 |

Metric source: https://github.com/TianGzlab/scPerturbBench/blob/907664e6529d30f1c9db33fb28d64c67ff694a1f/Metrics_code/Task1_2_delta_direction_acc.py (blob SHA ef60b9a1b5c5322af6a40380bb9a0ad41f31d831).

The binary metric computes positive = delta > 0 for both predicted and true values, then averages equality. Exact zero and negative effects therefore map to the same class. Arithmetic means below are over per-condition rows; they are not pooled per-cell estimates and have no uncertainty intervals.

## NoPerturb row means

| Task | Binary direction agreement | Delta Pearson | R² |
|---|---:|---:|---:|
| Unseen perturbations | 0.619633 | 0.000000 | 0.949647 |
| Combinations | 0.532005 | 0.000000 | 0.968709 |
| Cell-state transfer | 0.672341 | 0.000000 | 0.163780 |

The no-op predictor returns zero perturbation effect. Since zero is mapped to False, it receives agreement credit for observed effects that are zero or negative. Therefore binary direction agreement is prevalence-sensitive and cannot by itself distinguish a model that predicts a perturbation-specific response from a no-op model.

For context, Task 1 PerturbNet row means are 0.681928 direction agreement and 0.606784 delta Pearson; Task 2 means are 0.666554 and 0.544024. This is not a universal method ranking.

## Interpretation boundary

This identifies a limitation of one direction metric in isolation; it does not invalidate the broader PerturbArena benchmark, its other metrics or its task coverage. This audit does not establish the exact proportion of neutral genes, rerun methods or raw single-cell samples, or establish a causal/mechanistic effect.

The local response adds neutral-aware classes, no-op-relative skill, distribution diagnostics, disjoint-control scoring and explicit split audits. See V0.8_RESEARCH_PROGRAM.md and PERTURBATION_FALSIFICATION_PROTOCOL.md.
