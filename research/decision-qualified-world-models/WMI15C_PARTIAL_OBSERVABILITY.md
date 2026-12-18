# WMI-15C — Belief quality and decision sufficiency under partial observability

**Status:** protocol specified; experiment not yet run.

## Question

Does explicit uncertainty over hidden state improve decisions beyond point-state prediction, recurrent memory, or generic confidence estimates?

## Design

Construct POMDP families with known latent state and controllable observation channels. Vary:
- observation aliasing and sensor dropout;
- delayed and noisy observations;
- hidden confounders;
- nonstationary observation models;
- action-dependent sensing;
- correlated transition/observation parameter uncertainty;
- out-of-family dynamics.

Use paired worlds in which observation histories are identical but hidden-state posterior or action consequences differ. Include exact finite POMDPs for oracle belief updates and larger approximate cases.

## Methods

- Exact Bayesian filter on small instances.
- Particle filter / POMCP or POMCPOW where appropriate.
- Recurrent policy (LSTM/Transformer).
- Point-estimate learned state model.
- Joint transition-observation model family.
- Decision-sufficient envelope with explicit abstention.
- Model-free policy and oracle-state policy as controls.

## Tasks

1. Belief calibration: score posterior probabilities against latent states.
2. Value of information: choose whether and when to request an observation.
3. Action selection: measure regret under matched belief ambiguity.
4. Active sensing: select measurements by expected decision value, not entropy reduction alone.
5. Drift: detect when observation likelihood changes and avoid reusing stale calibration.

## Metrics

- log score and Brier score for latent-state events;
- expected calibration error only as a secondary descriptive statistic;
- posterior coverage and sharpness;
- expected value of sample information net of acquisition cost;
- action regret, success, constraint violation and abstention;
- observation count, latency and compute;
- false confidence and false-safe rates under shift.

## Failure controls

- Same marginal observation likelihood with different latent posterior.
- Same posterior mean with different tail risk.
- Incorrect independence assumption between transition and observation parameters.
- Missing-not-at-random sensor dropout.
- Adaptive observation selection with a held-out audit stream.
- Model-bank misspecification and an oracle model outside the candidate family.

## Advancement criterion

Explicit beliefs must improve decision utility or reduce false-safe behavior at matched resources, with calibrated coverage on in-family tests and clearly reported degradation/abstention out of family. A better posterior score without a decision improvement is not sufficient.
