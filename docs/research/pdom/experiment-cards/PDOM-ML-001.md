# PDOM-ML-001 — Grouped generalization and decision-value benchmark

**Status:** offline benchmark design; no model score or SOTA claim.

## Objective

Predict application-specific outcomes and select experiments without leakage across publications, labs, reactors, material families, crops or lots.

## Data contract

Preserve source article, table/figure, lab, reactor, electrode/head, gas, substrate/material or crop, cultivar, lot, matrix, measurement method, extraction confidence, normalization, missingness and unit-conversion provenance. Public literature is development data, not sealed holdout.

## Evaluation ladder

1. Random-row split for historical comparability only.
2. Leave-one-paper-out.
3. Leave-one-lab-out.
4. Leave-one-reactor/head-out.
5. Leave-one-material-family or crop-family-out.
6. Prospective frozen cohort collected after model and threshold freeze.

## Baselines

Physics/chemistry-informed equations where justified; linear and mixed-effects models; random forest; gradient boosting; Gaussian processes for small data; calibrated ensembles only if data justify them. For acquisition compare random, space-filling, uncertainty/disagreement, residual/hard-case selection and exact oracle on small synthetic instances.

## Metrics

Group-wise and worst-group error; predictive interval coverage and width; calibration; selective risk/coverage; OOD detection recall/false rejection; false-safe rate; decision regret versus exact oracle; cost per useful experiment; time, energy, sample and compute budgets.

## Hard gates

No mechanism claim where not identifiable. No random-row metric as evidence of external generalization. No sealed-holdout claim for public tasks. Learned models may propose experiments but cannot authorize physical execution or relax safety limits.
