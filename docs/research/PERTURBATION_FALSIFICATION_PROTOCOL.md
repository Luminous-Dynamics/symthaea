# Perturbation falsification protocol

## Before fitting
- Pin raw-data release, file digest, genome build, gene identifiers and licensing.
- Define biological experimental unit, donor, replicate, batch, cell type and perturbation IDs.
- Freeze train/validation/test manifests before tuning.
- Declare the task: unseen perturbation, unseen combination, cell-type transfer, donor transfer or batch transfer.
- For combination tests, train on each component as a singleton and hold the pair out.
- Record each method's prior networks, pretrained data, tuning data, compute and source commit.

## Before scoring
- Align genes by stable identifiers and a frozen order.
- Freeze normalization and the control reference.
- Create control-vs-control pseudo-contrasts without test perturbation outcomes.
- Estimate per-gene neutral bands from the control null, or preregister assay-unit thresholds.
- Partition observed-effect and predicted-effect controls independently.
- Verify control partitions by sample/cell IDs and, for confirmatory work, biological-replicate IDs.
- Retain no-op and assay positive controls. No-op is not a positive control.

## Required reporting
1. Expression-level and perturbation-delta errors.
2. Delta correlation and effect magnitude ratio.
3. Negative/neutral/positive accuracy, balanced accuracy, macro-F1, support and confusion matrix.
4. Skill over no-op with uncertainty interval.
5. DRF only with documented positive/negative controls and theoretical perfect score; report the exact positive-control construction.
6. Distribution calibration and under-dispersion.
7. Differential-expression recovery with a prespecified definition.
8. Combinatorial interaction residual/error.
9. Per-dataset, cell-type, donor and batch results, including missingness.
10. Runtime, memory, prior knowledge, training-data exposure and tuning budget.
11. Decision utility only when costs, constraints and an independent outcome oracle are defined.

## Stop conditions
- Stop confirmatory ranking when split leakage exists.
- Downgrade shared-control delta correlation to exploratory unless independently split controls are used.
- Do not report a binary sign score as the sole direction endpoint.
- Do not claim calibrated superiority from DRF arithmetic alone; reproduce the positive-control predictor.
- Do not claim causal mechanism or biological efficacy from observational prediction data alone.


## Inference and uncertainty

- Aggregate gene/cell outcomes within the biological replicate, donor or other
  true experimental unit before uncertainty estimation.
- Use paired cluster bootstrap for paired model-vs-baseline comparisons when
  the same independent units are evaluated by both methods.
- Keep donor, replicate, condition and batch nesting explicit. A donor with
  multiple replicates or cell types must not be counted as multiple independent
  donors.
- Report the number of independent units, seed, resample count, interval method
  and unit of resampling.
- A bootstrap proportion above zero is descriptive; it is not a p-value.
- With few independent biological units, disclose limited power and use a
  design-appropriate hierarchical model or randomization procedure rather than
  manufacturing precision from thousands of genes.
