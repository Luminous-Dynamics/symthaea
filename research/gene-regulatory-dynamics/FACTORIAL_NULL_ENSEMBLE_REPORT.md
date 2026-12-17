# Exact function-uniform Boolean-network ensemble: v0.7 pilot

## Question

Does the local-rule property of canalization predict synchronous perturbation
robustness and attractor repertoire when the wiring diagram is held fixed?

This pilot is deliberately small and exhaustive. It is designed to expose
confounding and validate the benchmark pipeline, not to establish a biological
law.

## Design

- Network size: 4 Boolean nodes.
- Wiring: fixed directed circulant topology; node i reads (i-1) mod 4 and
  (i-2) mod 4.
- Local rules: all 16 possible two-input Boolean truth tables.
- Ensemble: every 4-tuple of local functions is enumerated exactly once
  (16^4 = 65,536 networks). This is exact function-uniform enumeration for
  the complete two-input function class; it is not a BoolForge run.
- Update semantics: synchronous and deterministic.
- Dynamical analysis: exact state-space traversal of all 16 states per network.
- Perturbation metric: mean one-step Hamming distance between the next states
  of every state and each of its four single-bit flips (Derrida-style average).
- Attractor metrics: attractor count, periodic-attractor count, mean cycle
  length, basin entropy and largest basin fraction.

## Results

Across the complete finite ensemble:

- Pearson correlation between network canalizing-rule fraction and the exact
  one-bit perturbation metric: r = -0.7559.
- A descriptive standardized linear model controlling for network-level mean
  rule bias, variance of local-rule bias, and mean number of essential inputs
  assigns canalization coefficient -0.5625; full-model R² = 0.9370.
- The partial R² for adding canalization to the reduced model is 0.8200
  (fraction of reduced-model residual sum of squares removed). This is
  descriptive and is not a causal or out-of-sample claim.

Exact matched strata provide additional checks:

| Exact matching controls | Matched strata | Mean high-minus-low canalization Derrida | Negative / zero / positive strata |
|---|---:|---:|---:|
| Mean network bias + local-rule bias variance | 34 | -0.3926 | 34 / 0 / 0 |
| Mean network bias + mean essential-input count | 29 | -0.4069 | 23 / 6 / 0 |
| Local-rule bias variance + mean essential inputs | 7 | -0.4286 | 5 / 2 / 0 |
| All three controls simultaneously | 0 | Not estimable | No exact overlap |

The all-three-controls row is important: this finite ensemble does not contain
exact common-support strata for a fully matched three-way comparison. The
regression includes all three controls, but that does not substitute for
three-way matching or causal identification.

The attractor-repertoire result is not simply “more canalization is better.”
Mean periodic-attractor counts and mean cycle lengths generally decline as
the canalizing fraction rises from 0.25 to 1.0, while the largest basin fraction
increases. The zero-canalization subset contains only 16 XOR/XNOR-only networks
and is a special edge case with one fixed attractor per network in this topology.

## Interpretation

For this fixed four-node topology and exhaustive two-input rule ensemble,
canalization is associated with lower one-step perturbation propagation. In the
same design it is also associated with a change in dynamical repertoire: higher
canalization produces larger dominant basins and, across the 0.25–1.0 groups,
fewer/shorter periodic attractors on average.

This motivates a stability–repertoire hypothesis: local-rule canalization may
move a network along a task-dependent trade-off frontier rather than simply
maximize a universal notion of robustness.

## What this does not show

- It is not a dataset of real gene-regulatory networks.
- It is not a reproduction of BoolForge or the 2026 published Boolean-GRN data.
- It does not test stochastic/asynchronous update schemes.
- It does not measure strategic game performance or task generalization.
- It does not establish causality in living systems.
- The 65,536 networks share one topology and use four nodes only.

## Next confirmatory experiment

Use BoolForge's function-uniform generators to construct a preregistered
factorial ensemble across multiple topologies, in-degree distributions,
canalizing depths/layers, local bias, redundancy and effective degree. Then
measure exact/approximate synchronous and asynchronous dynamics, temporal
reservoir task scores, active intervention cost and generalization under held-out
input processes. Include topology- and function-matched nulls, and preserve
separate task metrics rather than collapsing them into an “intelligence score.”

## Reproduction

Run:

\`\`\`bash
python function_uniform_exact_ensemble.py
\`\`\`

Install the dependency listed in requirements.txt first. The script writes a
65,536-row CSV and summary JSON under results/.
