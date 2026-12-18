# Dirichlet-mixture confidence sequences for categorical handoff rows

**Status:** research reference implementation, 2026-12-18.
Script: \`scripts/verify_multinomial_confidence_sequence.py\`.

## Why this is needed

The fixed-time Weissman/Bonferroni receipt is valid at a predeclared sample
size. The alpha-spending script makes a sequence of repeated fixed-time tests
valid across epochs, but it is still a conservative union-bound baseline.
Adaptive control naturally revisits a state-action row an unknown number of
times, and may stop when its confidence set becomes sufficiently narrow.
The uncertainty object should be valid at every visit count.

## Mixture e-process

For an outcome alphabet of size k, let \(X_1,\dots,X_t\) be conditionally
i.i.d. categorical observations from a fixed row \(p\). With Dirichlet prior
\(q\sim\mathrm{Dirichlet}(a,\dots,a)\), define

\[
M_t(p)=\int_{\Delta_{k-1}}\prod_{s=1}^{t}\frac{q_{X_s}}{p_{X_s}}
\,\mathrm{Dirichlet}_a(dq)
=\frac{B(c_t+a\mathbf 1)}{B(a\mathbf 1)}
\prod_{j=1}^{k}p_j^{-c_{t,j}}.
\]

For every fixed true \(p\), this is a nonnegative mean-one martingale under
the categorical sampling law. Ville's inequality implies

\[
\Pr_p\left(\exists t\geq 1:M_t(p)\geq 1/\delta\right)\leq\delta.
\]

Thus \(\mathcal C_t=\{p:M_t(p)<1/\delta\}\) is a time-uniform confidence
sequence: the true row remains inside at every sample count, with probability
at least \(1-\delta\). Bonferroni with \(\delta=\alpha/M\) covers a predeclared
family of M candidate rows simultaneously, including adaptive stopping and
post-selection among that fixed family.

## TV-radius conversion

A handoff requires a bound on any event over the full destination/time/NEVER
alphabet. The implementation converts the joint simplex confidence region to
a conservative TV radius:
\[
\sup_{p\in\mathcal C_t}\|p-\hat p_t\|_{\mathrm{TV}}
=\max_{A\subsetneq\{1,\dots,k\}}\left[
\sup_{p\in\mathcal C_t}p(A)-\hat p_t(A)\right].
\]

For a fixed subset A and total mass \(x=p(A)\), the categorical log-likelihood
is maximized by distributing probability within A and its complement in
proportion to the observed counts. The resulting one-dimensional concave
constraint is solved by bisection. The maximum over all nontrivial outcome
subsets gives an enclosing TV ball. Enumeration costs \(O(2^k)\), appropriate
for small destination/time alphabets; larger alphabets need a dedicated
convex optimizer or a different certified bound.

An empty confidence set is a fail-closed event: the reported radius is 1 and
the caller must abstain/revalidate. It is not a success certificate.

## Exact optional-stopping validation

The script computes, using rational dynamic programming over count vectors,
the probability that the true row is ever excluded up to a finite horizon.
For the current fixtures:
- binary \(p=(1/2,1/2)\), horizon 10: exact exclusion probability \(1/512\);
- ternary \(p=(1/2,1/3,1/6)\), horizon 8: exact exclusion probability
  \(13/31104\).

Both are below per-row alpha \(0.05/9\). These checks are exact for the
specific probability vectors and finite horizons; the time-uniform theorem
comes from the mixture-martingale/Ville argument, not from finite enumeration.

## Width comparison

The self-test reports TV radii for balanced/skewed binary and balanced/rare
ternary laws at sample sizes 30, 100, 400, 1,000 and 10,000, comparing:
- Dirichlet-mixture confidence sequence;
- fixed-time Weissman/Bonferroni;
- Weissman with the alpha allocation for calibration epoch 100.

Representative expected-count widths at n=400:
- balanced binary (200,200): mixture CS 0.1015, fixed Weissman 0.0858;
- skewed binary (360,40): mixture CS 0.0725, fixed Weissman 0.0858;
- balanced ternary (133,133,134): mixture CS 0.1162, fixed Weissman 0.0934;
- rare ternary (360,36,4): mixture CS 0.0854, fixed Weissman 0.0934.

So the mixture CS is distribution-adaptive, not uniformly tighter. It has a
different guarantee: time-uniform validity under optional stopping without
spending alpha over each sample count. The alpha-spent Weissman radius at
epoch 100 is wider in these examples.

## Validity assumptions

- The outcome distribution for a source-state/controller row is stationary
  throughout the confidence sequence.
- Observations from that row, in their order of visits, are conditionally
  independent categorical draws from the same p. This can hold for a fixed
  stationary Markov transition row under appropriate state/action
  conditioning; it fails for hidden nonstationary context or unmodelled
  history-dependent dynamics.
- Candidate row family M is declared before sampling/selection. Adding new
  rows adaptively requires a separate candidate-family alpha allocation.
- The environment/controller/state/clock/target/calibration identity is
  bound into the certificate epoch. Within-epoch physical drift still needs a
  monitor or fresh audit observations.
- Numerical bisection is currently float-based; the e-process logic and small
  horizon checks are exact in probability arithmetic, but the production
  radius computation needs outward-rounded interval arithmetic before being
  used as a formally verified safety gate.

## Relation to stronger MDP-specific methods

Kueffner et al. (arXiv:2606.25797, 24 June 2026) develop MDP-specific
confidence sequences for online statistical model checking, including
stitched, betting and test-martingale methods. Their paper reports substantial
sample-efficiency gains over classical union-bound approaches, around 50x
fewer samples on average in their tested suite. They also derive direct
confidence sequences for MDP reachability values; those may be more efficient
than first bounding every transition probability and then propagating TV.

Ryu & Wornell (ICML 2024) develop gambling-based confidence sequences for
bounded random vectors. Howard et al. (2021) provide general time-uniform
confidence-sequence foundations. Robust Anytime Learning of MDPs (NeurIPS
2022) combines online learning and robust policy improvement.

The present Dirichlet mixture is a categorical-row baseline, not an attempt
to reimplement or beat Kueffner's MDP-tailored ValueTest. A meaningful next
comparison should test:
1. row-wise categorical CS then TV composition;
2. MDP-specific value CS directly on the deadline-success objective;
3. robust MDP ambiguity-set planning;
4. RTL's typed joint destination/time/NEVER handoff pipeline.

Value CS may reduce sample cost but it does not necessarily provide the full
joint outcome law needed for handoff composition, auditing and downstream
event queries. A hybrid may use a value CS for the selected event and retain
the typed full-law model for provenance, diagnosis and composition.

## Sources

- Kueffner et al., *Confidence Sequences for Online Statistical Model Checking
  of MDPs* (2026): https://arxiv.org/abs/2606.25797
- Ryu & Wornell, *Gambling-Based Confidence Sequences for Bounded Random
  Vectors* (ICML 2024): https://proceedings.mlr.press/v235/ryu24a.html
- Howard et al., *Time-uniform, nonparametric, nonasymptotic confidence
  sequences* (Annals of Statistics 2021): https://arxiv.org/abs/1810.08240
- Suilen et al., *Robust Anytime Learning of Markov Decision Processes*
  (NeurIPS 2022):
  https://proceedings.neurips.cc/paper_files/paper/2022/hash/b931c44c35ce09e942edab7003eb3daa-Abstract-Conference.html
