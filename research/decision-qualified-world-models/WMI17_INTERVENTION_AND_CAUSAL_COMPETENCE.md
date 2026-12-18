# WMI-17 — From association to belief and intervention competence

**Status:** protocol specified; external benchmark integration not yet run.

## Motivation

A model that predicts correlations may still misunderstand hidden state and fail to predict the effect of an intervention. WMI-17 tests these capabilities separately on the same generated worlds.

CivWorldBench is a directly relevant external precedent: it combines association forecasts, hidden-state inference and paired intervention prediction in a structured multi-agent engine. DQWM should first reproduce or adapt an established benchmark rather than claim to have invented this task family.

## Three capability levels

L1 — Association forecasting:
- predict future observable quantities/events under the current policy and environment.

L2 — Belief inference:
- infer hidden state, latent mechanism parameters and uncertainty from partial observations.

L3 — Intervention prediction:
- predict outcomes under a specified intervention, with matched control and placebo arms.

## Benchmark design

Use a simulator with recorded latent state, policy, transition parameters and reproducible checkpoints. At each checkpoint, generate:
- unmodified control continuation;
- repeated control continuation to quantify simulator stochasticity;
- intervention continuation;
- placebo intervention continuation.

Use paired random streams where the simulator permits common random numbers. If interventions alter random-number consumption, quantify the resulting variance and compare each intervention with its own rerun control.

## Baselines

- persistence and trend forecasts;
- domain-specific reference predictors;
- recurrent sequence model;
- explicit Bayesian state estimator;
- causal model with known graph;
- learned world model;
- oracle hidden state and oracle transition model;
- random/irrelevant intervention negative control.

## Metrics

- proper scoring rules for probabilistic forecasts;
- quantile CRPS for continuous outcomes;
- hidden-state accuracy with class imbalance adjustment;
- intervention effect direction and magnitude error;
- placebo specificity;
- paired effect-estimation error;
- downstream decision regret under intervention;
- calibration by intervention type and shift family.

## Critical controls

- Direction correct but effect magnitude wrong.
- High association score with poor latent-state inference.
- Confounded observational predictor.
- Placebo incorrectly predicted to have a large effect.
- Intervention outside training support.
- Policy/controller shift with fixed physical dynamics.
- Mechanism shift with fixed observation distribution.

## Advancement criterion

A model must improve intervention-effect calibration and decision utility over observational baselines, not merely predict direction above chance. It must also distinguish true interventions from matched placebos and report uncertainty over effect magnitudes.
