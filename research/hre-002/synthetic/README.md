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


## Reproduction

From the research directory:

```bash
python3 -m pip install -r requirements-synthetic.txt
python3 -m unittest discover -s tests -v
python3 scripts/synthetic_counterexamples.py --output reports/synthetic_counterexamples.v1.json
```

The generated JSON records the configuration and random-seed ranges. The runner uses NumPy only. Confidence intervals use a large-df Cornish–Fisher approximation and are a diagnostic, not publication-grade inferential evidence.


## 3. Phase-information counterexample (HAP-002C)

The executable `scripts/haplotype_phase_counterexample.py` constructs double heterozygotes with identical unphased dosage (1,1) but either cis `11|00` or trans `10|01` phase. In the positive synthetic condition, the outcome depends on the cis `11` haplotype. In the negative control, it does not.

The simulation varies independent phase-label error at 0, 0.1, 0.3 and 0.5. The phase-aware model should lose its advantage as labels approach random guessing. Unknown or untrusted phase must be treated as unknown in empirical work, not imputed as a confident phase.

Run:

```bash
python3 scripts/haplotype_phase_counterexample.py --replicates 200 --n 5000 --output reports/haplotype_phase_counterexample.v1.json
```

The script reports held-out RMSE, relative change versus unphased dosage and phase-label accuracy. It is a synthetic counterexample, not a human genetic result.
