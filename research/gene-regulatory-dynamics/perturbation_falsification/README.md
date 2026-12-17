# Perturbation falsification bridge

A NumPy metric/protocol package for perturbation-response model evaluation.

It adds:
- neutral-aware negative/neutral/positive effect classes;
- balanced accuracy, macro-F1, per-class precision/recall and confusion matrices;
- delta MSE and skill against a zero/no-op predictor;
- independent control-reference scoring and replicate-aware leakage checks;
- response-variance calibration diagnostics;
- non-additive pairwise interaction residuals;
- split audits for unseen perturbations, unseen combinations with seen singleton components and cell-type transfer;
- the published Dynamic Range Fraction (DRF) equation for caller-supplied positive/negative controls and theoretical perfect scores.

The DRF implementation does not create the interpolated-duplicate positive control from Miller et al. (2026). The positive-control construction and full calibration protocol remain to be reproduced.

Run from the package directory:

    python -m pytest -q tests

All arrays must already be aligned by stable gene identifiers and normalized consistently. Neutral thresholds must be estimated from control-only pseudo-contrasts or preregistered. Do not use held-out perturbed outcomes to set them.

This code does not read AnnData, preprocess raw counts, infer a GRN or establish biological intervention efficacy.
