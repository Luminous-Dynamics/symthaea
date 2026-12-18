# Sequential validity across repeated calibration epochs

**Status:** exact synthetic reference calculation, 2026-12-18.
Script: \`scripts/verify_anytime_epoch_confidence.py\`.

The environment/data-epoch digest prevents accidental reuse across declared
contexts. A separate issue remains: repeatedly recalibrating the same
controller/environment with a fresh fixed-time confidence test at each epoch
can accumulate false-accept probability. One nominal 95% test per epoch is not
a 95% guarantee over 100 epochs.

This script compares:
- a fixed-time finite-alphabet Weissman TV radius applied independently at
  every calibration epoch; and
- a simple alpha-spending baseline with
  \`alpha_t = alpha * 6 / (pi^2 * t^2)\`.

The spending sequence has \`sum_t alpha_t = alpha\` by the Basel identity.
Each epoch's TV radius uses the epoch-specific alpha allocation. A union bound
therefore controls the probability of any false acceptance over an unbounded
number of calibration epochs, provided each fresh cohort satisfies the stated
categorical sampling assumptions and the candidate family is fixed.

## Exact benchmark

The example uses a binary categorical row under the null event probability
\(p=1/2\), 50 independent observations per fresh calibration epoch, nine
candidate source rows in the family, alpha 0.05, and 100 independent
calibration epochs. The exact binomial tail computes the probability that an
empirical lower bound exceeds the null event probability at any epoch.

The script reports:
- fixed-time radius and exact one-epoch false-accept probability;
- exact cumulative false-accept probability after 100 repeated fixed-time
  checks;
- the epoch-specific alpha-spent radii and exact cumulative false-accept
  probability; and
- the fraction of the family alpha used by the first 100 epochs.

This is an exact calculation for the specified null and sampling model, not
an empirical task/robot benchmark and not a new confidence-sequence theorem.

## Important comparison / novelty boundary

Dedicated confidence sequences already exist for bounded probability vectors,
and MDP-specific online statistical model checking has directly compared
confidence-sequence methods. Kueffner et al. (arXiv:2606.25797, June 2026)
report that their MDP-tailored methods outperform classical union-bound
approaches and use around 50x fewer samples on average than prior methods in
their tested suite. RTL should compare against those methods rather than
promote a crude alpha-spending construction as state of the art.

Additional references:
- Ryu & Wornell, Gambling-Based Confidence Sequences for Bounded Random
  Vectors (ICML 2024): https://proceedings.mlr.press/v235/ryu24a.html
- Howard et al., Time-uniform, nonparametric, nonasymptotic confidence
  sequences (Annals of Statistics 2021):
  https://arxiv.org/abs/1810.08240
- Kueffner et al., Confidence Sequences for Online Statistical Model Checking
  of Markov Decision Processes (2026):
  https://arxiv.org/abs/2606.25797
- Suilen et al., Robust Anytime Learning of Markov Decision Processes
  (NeurIPS 2022):
  https://proceedings.neurips.cc/paper_files/paper/2022/hash/b931c44c35ce09e942edab7003eb3daa-Abstract-Conference.html

## RTL follow-on

Replace the current fixed-n Weissman receipt for adaptive row sampling with
an MDP-appropriate probability-vector confidence sequence. It should support
repeated calibration, selection among operator candidates, and optional
stopping while preserving typed destination/time/NEVER outcome support.
Report coverage, set width, samples-to-decision, update latency, memory, and
task-level false-safe rate against the 2026 online-MDP confidence-sequence
baselines. The alpha-spending script here is a transparent correctness
baseline only.
