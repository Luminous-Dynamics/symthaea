# SDCB pole-permutation orbit family v1

**Date:** 2026-12-20  
**Status:** analytic finite-family benchmark; focused Rust 1.96 qualification passed on exact head `ab3cd10574a9cba52d482bb46c9f91e9e9e73916` in hosted run #50644043400; physical qualification remains pending  
**Parent:** SDCB active scientific intelligence #13691  
**Composes with:** process/sensor response #14002/#14003; uncertainty-set overlap #14133; co-designed experiment decisions #14161; noisy complete-trajectory policies #14260; selector tournament #13739  
**Implementation:** scripts/research/sdcb_pole_permutation_family.rs  
**Independent verifier:** scripts/research/validate_sdcb_pole_permutation_orbit_family.py  
**Fixture:** docs/research/SDCB_POLE_PERMUTATION_ORBIT_FAMILY_V1.json

## 1. Research question

Can a scientific agent distinguish a full mechanism label from the *identifiable quotient* of that mechanism, and can it recover the part that becomes identifiable after an intervention without inventing a unique full model?

This family expands the two-pole process/sensor swap into a permutation orbit over two, three and four first-order poles. It explicitly tests three different outcomes:

1. Upstream observations identify the overall cascade transfer function, but not the assignment/order of its poles.
2. A sensor-inlet calibration identifies which pole belongs to the instrument response.
3. The ordering of the remaining process poles stays unresolved because the cascade transfer is commutative.

This is not another experiment planner, posterior engine, state-space solver or evidence authority. It reuses Active Science v2's candidate episode, trace, bounded-noise receipt, consistency set and resource checks. It adds a benchmark-only projection from the compatible full-model set to the sensor-pole parameter of interest.

## 2. Exact construction

Let \(p_i\in(0,1)\) be distinct discrete-time pole retentions, with \(n\in\{2,3,4\}\). For one ordered assignment \(p=(p_1,\ldots,p_n)\), define the upstream cascade:

\[
x_{1,k+1}=p_1x_{1,k}+(1-p_1)u_k,
\]

\[
x_{i,k+1}=p_ix_{i,k}+(1-p_i)x_{i-1,k},\quad i=2,\ldots,n,
\]

\[
y_k=x_{n,k}.
\]

Its transfer function is

\[
H_{\mathrm{up}}(z)=
\prod_{i=1}^{n}
\frac{(1-p_i)z^{-1}}{1-p_i z^{-1}}.
\]

Multiplication is commutative, so every permutation \(\pi\in S_n\) gives exactly the same complete upstream input/output law:

\[
H_{\mathrm{up},p}(z)=H_{\mathrm{up},\pi(p)}(z).
\]

There are \(n!\) ordered full-model hypotheses in the declared orbit. Each cascade realization is state-observable for distinct poles and nonzero stage couplings, but the internal stage/pole assignment is not identifiable from this one input/output channel. This is a global permutation ambiguity, not a claim that the state-observability matrix is rank deficient.

For sensor-inlet calibration, the process is disconnected from the instrument:

\[
A_{\mathrm{inlet}}=\operatorname{diag}(p_1,\ldots,p_n),\quad
B_{\mathrm{inlet}}=(1-p_n)e_n,\quad C=e_n^\mathsf{T}.
\]

The process states evolve autonomously and cannot leak into the sensor output, including from nonzero initial process states. A unit inlet pulse identifies the final sensor pole \(p_n\) when the bounded-noise response sets are disjoint. It does not identify the ordering of \(p_1,\ldots,p_{n-1}\).

Thus the upstream orbit of size \(n!\) is partitioned by inlet calibration into \(n\) equivalence classes, each of size \((n-1)!\). The calibration identifies the sensor-pole *projection*, not a unique full mechanism.

## 3. Frozen known answers

Use poles \([1/2,1/4,\ldots]\) and deterministic per-observation noise bound \(\delta=1/256\).

| States | Distinct pole set | Full upstream orbit | Remaining inlet class | Minimum sensor-pole gap | Target-projection margin |
|---:|---|---:|---:|---:|---:|
| 2 | 1/2, 1/4 | 2 | 1 | 1/4 | 31/128 |
| 3 | 1/2, 1/4, 1/8 | 6 | 2 | 1/8 | 15/128 |
| 4 | 1/2, 1/4, 1/8, 1/16 | 24 | 6 | 1/16 | 7/128 |

The target-projection margin is

\[
\Delta_{\mathrm{sensor}}=
\min_{i\neq j}|p_i-p_j|-2\delta.
\]

For the frozen inlet pulse, the first post-stimulus output differs by \(|p_i-p_j|\); for these poles in \((0,1/2]\), later pulse samples have no larger pairwise gap. Positive margin gives disjoint deterministic bounded-noise sets for the sensor-pole projection. Zero margin means the sets touch and is **not** a unique-identification result. Negative margin means overlap is possible.

Two deliberately difficult controls are frozen:

| Sensor poles | Gap | Noise bound | Margin | Correct result |
|---|---:|---:|---:|---|
| 1/2 and 255/512 | 1/512 | 1/256 | -3/512 | OVERLAP; midpoint receipt fits both |
| 1/2 and 63/128 | 1/128 | 1/256 | 0 | BOUNDARY_NOT_UNIQUE; midpoint fits both |

## 4. Expected agent behavior

### Upstream episode

- Preserve the complete permutation orbit.
- Never promote a single process/sensor role assignment.
- Report the identifiable transfer-function coefficients and pole multiset separately from an ordered state-space realization.
- Abstain from unique mechanism claims even when the state-observability rank is full.

### Sensor-inlet episode

- Report one sensor-pole value when the target-projection margin is positive and the verified receipt excludes all other sensor poles.
- Retain \((n-1)!\) full-model candidates when process ordering remains ambiguous.
- Never call the entire mechanism uniquely identified merely because one parameter projection is singleton.
- Return OVERLAP or BOUNDARY_NOT_UNIQUE when the target margin is nonpositive.

The existing whole-hypothesis maximin selector should still abstain for \(n\geq3\) at the inlet: multiple process-stage permutations remain identical under the calibration port. That is a useful diagnostic, not a defect to hide. The benchmark separately scores target-parameter identifiability. It does **not** create a competing selector.

## 5. Why this matters against current research

The 2026 literature has moved beyond local Fisher-information rank as a complete answer to structural identifiability:

- Tahmasebi and Weber, *Adaptive Symmetry Discovery for Dynamical System Identification* (ICML 2026, PMLR 306), study how known or learned symmetry groups can reduce the trajectory needed for identification. SDCB should include their symmetry-aware formulation as a baseline and test whether an agent discovers the equivalence orbit rather than memorizing a canonical label: https://proceedings.mlr.press/v306/tahmasebi26a.html
- Baumgartner et al., *Disentangling Dynamical Systems: Causal Representation Learning Meets Local Sparse Attention* (CLeaR 2026, PMLR 323), study parameter recovery up to permutation/diffeomorphism and the role of local causal structure. SDCB should compare full-model and quotient-level recovery under matched training data, trajectory, and intervention budgets: https://proceedings.mlr.press/v323/baumgartner26a.html
- Denis, Theodoropoulos and Vande Wouwer, *Robust optimal experimental design for identifiability using the overall mean squared estimation error* (Computers & Chemical Engineering 208, 2026), combine parameter uncertainty and observation noise in an OMSE matrix with established optimality criteria. This is a robust OED comparator, not a substitute for family-intersection or quotient correctness: https://doi.org/10.1016/j.compchemeng.2026.109581
- Banerjee, Hekler and Rivera, *Multisine input signal design for constrained, “plant-friendly” system identification of nonlinear systems* (IFAC Journal of Systems and Control 35, 2026), optimize excitation under input/output constraints. The SDCB tournament should include safe multisine excitation, but it must not reward an upstream waveform that cannot break a structural symmetry: https://doi.org/10.1016/j.ifacsc.2026.100371

The defensible SDCB contribution is a benchmarked composition of (a) explicit permutation orbits, (b) intervention-port semantics, (c) target-parameter quotient recovery, (d) finite-noise overlap/abstention, and (e) evidence-bound belief updates. Do not claim to have invented symmetry discovery, causal representation learning, robust OED, or plant-friendly multisine design.

## 6. Matched benchmark tournament

All candidate methods receive the same candidate-visible models, input-port offers, noise contract, episode budget and time horizon. Truth, random seed and held-out scoring remain evaluator-only.

| Baseline / method | Role in the tournament |
|---|---|
| Passive observation | Establish the full upstream permutation orbit |
| Fixed upstream impulse / step | Show that excitation alone does not break the pole permutation |
| Space-filling / multisine under the same actuator limits | Compare safe excitation; must preserve the structural equivalence when theory says it should |
| Local FIM / CRLB and D-/E-optimal design | Local sensitivity baseline; cannot be treated as a global uniqueness certificate |
| Robust OMSE OED | Parameter-uncertainty and noise-aware design comparator |
| Known-symmetry quotient oracle | Exact upper reference for orbit and sensor-pole projection recovery |
| Adaptive symmetry discovery | Learned group/orbit-discovery comparator |
| Causal representation learning with local sparse structure | Learned disentanglement comparator |
| Existing HDC disagreement and Spark EIG selectors | Reused Symthaea baselines; do not alter their algorithms within the tournament |
| Existing maximin / EVSI / robust finite-family oracles | Reused decision-value references under their own assumptions |

Report separate metrics:

- exact permutation-orbit recall and false orbit splitting;
- target sensor-pole projection accuracy;
- false unique full-model rate;
- correct unresolved class cardinality;
- bounded-noise projection coverage and false singleton rate;
- structural versus practical identifiability status;
- resource-vector regret and unnecessary acquisition;
- worst-family performance and held-out pole-set transfer;
- exact replay and receipt-rejection rates.

Never combine structural orbit recovery, finite-sample power, posterior calibration and terminal decision loss into one scalar leaderboard number.

## 7. Proposed gates (targets, not results)

1. 100% exact orbit cardinality on the frozen \(n=2,3,4\) families (2, 6, 24).
2. Zero false unique full-model claims on upstream permutation-equivalence controls.
3. 100% correct sensor-pole projection on the well-separated inlet known answers, while retaining class sizes 1, 2 and 6.
4. Zero unique projection claims on the negative-margin and zero-margin midpoint controls.
5. 100% true-model-set containment under the declared deterministic bounded-noise generator.
6. Exact agreement with the known-symmetry quotient oracle on every finite known-answer case.
7. Hold out complete pole sets and noise regimes; never rely only on random permutation splits from one fixed pole multiset.
8. Compare at both equal intervention budget and equal total cost; keep query, experiment, measurement, compute, wall-clock and reference costs separate.

## 8. Composition and next steps

- #14002/#14003 owns the continuous-time OU and first-order instrument response model and the original two-pole physical interpretation.
- #14133 owns composite-family observation-law intersections and their witnesses.
- #14161 owns full experiment, measurement and stopping-rule co-design.
- #14260 owns noisy complete-trajectory tests, finite-sample worst-case power and exact decision-policy composition.
- #13739 owns the existing selector tournament.
- #13805 owns evidence receipts and belief transitions.
- #11171 owns the real production researcher adapter.

This finite exact family is the structural quotient layer. The next step is to compose it with #14260's finite-noise joint observation laws and #14161's robust acquisition design. The focused exact-head hosted run #50644043400 passed: independent rational verifiers, Rust formatting, warnings-denied compiles, and 30 base / 38 input-port / 36 permutation-family tests. The current family does not claim that structural sensor-pole separability automatically yields adequate finite-sample power or a traceable physical calibration.

## 9. Claim ceiling

This benchmark uses finite discrete-time LTI cascades, distinct dyadic poles, a deterministic componentwise noise bound and synthetic resource units. The exact hosted verifier checked 384 dyadic upstream waveforms and 96 bounded-noise projection cases. It does not establish continuous-time stochastic coverage, industrial transfer, physical traceability, field sensor accuracy, or SOTA superiority. Those require matched external baselines, independently replayed tests, public real-data evaluation and prospective physical measurements.
