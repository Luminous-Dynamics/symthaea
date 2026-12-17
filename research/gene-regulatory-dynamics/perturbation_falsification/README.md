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
- the published Dynamic Range Fraction (DRF) equation for caller-supplied positive/negative controls and theoretical perfect scores;
- paired cluster-level bootstrap intervals for candidate-vs-baseline comparisons over independent biological evaluation units.

The DRF implementation does not create the interpolated-duplicate positive control from Miller et al. (2026). The positive-control construction and full calibration protocol remain to be reproduced.

The cluster bootstrap requires one aggregated score per independent unit ID, such as donor or biological replicate. Repeated IDs are rejected to discourage gene/cell pseudoreplication. The bootstrap proportion above zero is descriptive, not a p-value.

Run from the repository root:

    python -m pip install -r research/gene-regulatory-dynamics/perturbation_falsification/requirements-test.txt
    python -m pytest -q research/gene-regulatory-dynamics/perturbation_falsification/tests

All arrays must already be aligned by stable gene identifiers and normalized consistently. Neutral thresholds must be estimated from control-only pseudo-contrasts or preregistered. Do not use held-out perturbed outcomes to set them.

This code does not read AnnData, preprocess raw counts, infer a GRN or establish biological intervention efficacy.
