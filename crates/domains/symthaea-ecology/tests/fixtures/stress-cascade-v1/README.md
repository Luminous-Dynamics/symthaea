# STRESS-CASCADE-001 fixtures

All fixture records are synthetic. They do not represent measured chemical exposures, field conditions or real biological effects.

- `additive-panel.json`: additive null with two measured stressors and a colony outcome.
- `synergistic-panel.json`: synthetic response case with joint effect beyond the declared additive expectation.
- `antagonistic-panel.json`: synthetic response case with a buffering interaction.
- `proxy-only-panel.json`: a proxy is explicitly labelled proxy-only and is not represented as measured organism dose.
- `not-sampled-panel.json`: unsampled exposure has no numeric zero.
- `comparison-cases-v1.json`: scenario list and expected qualitative oracle.

These are schema/semantic sanity fixtures, not a blind prediction benchmark. A confirmatory leaderboard needs a sealed challenge set, held-out sites/seasons and empirical datasets.
