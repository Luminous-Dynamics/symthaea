# HRE-002 deterministic synthetic counterexamples

These counterexamples are generated from known data-generating processes. They are intended to test benchmark logic, not estimate biological prevalence or model performance.

## 1. True effect modification

Two cohorts share the same causal variant effect at modifier state M=0 (beta=0.35) and the same interaction (beta_int=0.50), but have different modifier frequencies (0.15 vs 0.75). A variant-only regression reports different marginal effects because the distribution of M differs. A model with V, M and V×M recovers the conditional variant effect and interaction.

## 2. LD/tagging confounding

The causal variant V has a constant effect (beta=0.60) in both cohorts. A non-causal tag T has different LD with V (copy fidelity parameters 0.85 vs 0.25). The marginal association for T differs substantially across cohorts, while conditioning on V recovers the same causal effect and drives the residual tag effect toward zero.

The two examples are deliberately distinct:
- a real genotype-by-background interaction can create a differing marginal effect;
- differing LD can create differing tag-marker effects when the causal effect is constant.

HRE must not label either pattern as a genetic-background mechanism without appropriate conditioning and evidence.

See `../reports/synthetic_counterexamples.v1.json` for seeds, parameters, means and intervals.
