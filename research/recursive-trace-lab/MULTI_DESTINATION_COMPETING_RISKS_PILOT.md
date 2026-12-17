# Multi-destination competing-risks handoff pilot

**Status: synthetic screening benchmark, 2026-12-18. Not an SOTA comparison.**

## 1. Question

Can a handoff model predict a joint first-destination / elapsed-time law across multiple mutually exclusive targets, survive random right-censoring, and compose across two unpracticed stages without creating or losing probability mass?

The benchmark compares:
1. Independent one-vs-rest destination survival models, followed by an explicit simplex projection.
2. A discrete cause-specific competing-risks model with mutually exclusive target causes, a never-arrival cause, and a no-event category.
3. A learned finite-state transition model converted to destination/time probabilities through its phase-type structure.
4. An oracle phase-type distribution using the true transition model.
5. A direct end-to-end competing-risks model trained on composed-route outcomes.

This is a controlled mathematical/mechanistic pilot. It does not establish superiority over ExAbs-JEPA, Te-LAWM, or any published benchmark.

## 2. Environment and observation protocol

The environment has two sequential handoffs.

- Stage 1 begins at S and has three competing target states A, B, C plus an absorbing non-arrival trap U.
- Stage 2 begins at whichever of A, B, C was reached and has three competing final targets X, Y, Z plus an absorbing non-arrival trap U2.
- Each stage includes hidden transient states and self-loops, so first-hit times have nontrivial distributions.
- The final evaluation horizon is 16 raw transitions.
- Training attempts are independently administratively censored at budgets sampled from {2, 3, 4, 6, 8, 12, 16}. Censoring is independent of the transition process by construction.
- A trajectory that enters U/U2 is an observed never-arrival competing event. A trajectory still in a transient state at its budget is right-censored, not labelled a failure.
- Stagewise training observes 800 attempts from S and 800 attempts from each of A/B/C: 3,200 stage attempts. It does not train on complete two-stage route rollouts.
- The direct flat baseline receives 3,200 complete-route practice attempts. Both therefore receive the same attempt count, but the flat baseline observes more raw transitions because it executes both stages per route attempt.

The learned phase-type model is more structurally informed than the survival baselines: it sees the full observed state paths and is given the valid successor-support graph. That graph is privileged information from the synthetic generator and must be removed or learned in a confirmatory benchmark. The event-only survival estimators receive destination/time/censor labels but not the interior state paths. This is an explicit information mismatch, not an information-matched superiority comparison.

## 3. Estimators

### Independent one-vs-rest survival

A separate binary hazard is fitted for each destination, treating other destinations as censoring events. Such estimates are not mutually exclusive cause probabilities. The benchmark records their raw combined event mass, then applies a deliberately explicit proportional simplex projection so a probability score can be computed. The projection is a negative-control repair, not a principled competing-risks estimator.

### Discrete competing risks

At each discrete time, the risk set includes attempts still observed and event-free immediately before that time. A multinomial hazard is estimated over:
- target A/B/C (or X/Y/Z);
- NEVER (entry into the absorbing non-arrival trap);
- no event at this time.

Cumulative incidence is formed from the shared event-free survival mass. Random administrative censoring removes attempts from subsequent risk sets. The output is a normalized, mutually exclusive destination/time distribution plus residual no-hit-by-horizon mass.

### Learned phase-type model

Observed transient-state transitions are counted from the same stagewise trajectories. Each row is smoothed with a Dirichlet prior restricted to the known allowed-successor graph. The learned transition kernel is then propagated to obtain the joint first-hit destination/time distribution. This preserves the shared transition structure and composes stage-1 destination probabilities with the appropriate stage-2 law.

The oracle phase-type model uses the exact transition matrices and is an upper bound for this synthetic environment.

### Flat route-level competing risks

A separate competing-risks estimator is trained on direct complete-route attempts. It has more observed primitive transitions on average than the stagewise dataset, but it is not given the component-specific state-transition factorization used by the phase-type model.

## 4. Results

20 independent seeds; 800 attempts per stage source; 3,000 held-out composed-route episodes per seed; horizon 16. Intervals below are normal-approximation 95% intervals across seeds.

| Method | KL ↓ | Expected multiclass Brier ↓ | Integrated CIF Brier ↓ | Max CIF error ↓ | Held-out NLL ↓ | Predicted deadline success | True deadline success |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent marginals + simplex projection | 1.1459 | 0.17040 | 0.056515 | 0.1744 | 3.3518 | 0.9282 | 0.5465 |
| Discrete competing risks | 0.00964 | 0.001629 | 0.001199 | 0.0238 | 2.1368 | 0.5118 | 0.5465 |
| Learned phase-type | 0.00442 | 0.001608 | 0.001251 | 0.0211 | 2.1324 | 0.5116 | 0.5465 |
| Oracle phase-type | 0.00000 | 0.000000 | 0.000000 | 0.0000 | 2.1340 | 0.5465 | 0.5465 |
| Flat route competing risks | 0.05138 | 0.001874 | 0.001252 | 0.0227 | 2.1729 | 0.5090 | 0.5465 |

The oracle NLL is a finite-sample estimate on held-out rollouts; it need not be numerically lower than every fitted model's NLL in each sample. KL and expected Brier compare the predicted law directly with the exact theoretical law.

### Key diagnostics

- Independent one-vs-rest raw event mass averaged **2.4537** at stage 1 and **2.3215** at stage 2, before projection. The model was estimating overlapping/net risks as though they were jointly realizable destination probabilities. Its post-hoc projection still left very poor deadline calibration.
- The proper discrete competing-risks estimator and learned phase-type estimator preserved total mass at every stage and after composition.
- The phase-type model's paired KL difference versus stagewise competing risks was -0.00522 (95% CI [-0.00610, -0.00434]); the paired held-out NLL difference was -0.00437 (95% CI [-0.00508, -0.00367]).
- Expected multiclass Brier was effectively tied: phase-type minus competing-risks -0.000021 (95% CI [-0.000097, +0.000055]). Integrated CIF Brier was also slightly worse for phase-type (0.001251 vs 0.001199), while the maximum CIF absolute error was slightly lower (0.0211 vs 0.0238). The pilot does not show broad dominance on all metrics.
- The phase-type deadline estimate was 0.5116 against the true 0.5465. It still underestimates deadline success by about 3.5 points; calibration is not solved. The added integrated CIF Brier evaluates every intermediate budget, not only the final horizon.
- The learned stagewise phase-type model saw about 8,014 observed training transitions, while the flat route baseline saw about 12,047. Training attempt counts were equal (3,200), but telemetry and observed primitive-transition budgets differed.

## 5. Interpretation

1. **Joint event semantics matter.** Independent per-destination survival outputs are not a valid competing-risks distribution. A simplex projection can restore mass but cannot restore the correct dependence among mutually exclusive outcomes.
2. **A proper competing-risks baseline is strong.** It achieved low KL and Brier scores. RTL must compare against it rather than a deliberately weak independent-AM strawman.
3. **The phase-type factorization is promising but not yet proven superior.** It modestly improved KL and NLL here, but the expected Brier difference was indistinguishable from zero, and it used full interior state paths plus known graph support.
4. **Compositional structure is the hypothesis to test.** The phase-type model reuses observed local transition rows to construct a joint distribution for a two-stage route that was not directly observed by its stagewise training procedures. This needs to generalize under unseen combinations and contexts, not merely this known topology.
5. **The deadline estimate is still under-calibrated.** Any claims about time-critical planning require budget-stratified calibration and censor-aware tail evaluation.

## 6. Limitations and negative controls still required

- One hand-designed finite chain pair; only 20 training seeds.
- The model receives privileged allowed-successor topology.
- Transition probabilities are stationary, fully observable by state label, and Markov.
- No continuous latent state, image encoder, controller drift, hidden history, or non-Markov execution effects.
- The route-level and stagewise models receive different state-path information and differ in observed primitive transitions.
- The independent baseline is intentionally a one-vs-rest negative control, not a faithful ExAbs Achievability Model reproduction.
- No official OGBench tasks or real controller are included.
- No confidence sequence or formal statistical guarantee is claimed.

Required next controls:
1. Hide the successor topology and learn it from trajectories; include false-positive and false-negative support edges.
2. Match telemetry exactly across endpoint-survival and transition-kernel estimators.
3. Add time-varying transition probabilities, controller-version changes, and state-history-dependent effects that violate the Markov assumption.
4. Add many unseen waypoint combinations and layouts, not only held-out route rollouts.
5. Tune all baselines on an explicit validation split; report calibration by budget and destination.
6. Include non-parametric Aalen-Johansen, discrete hazard neural survival, and an ExAbs-compatible Achievability Model with the same executor and censoring protocol.
7. Compare against Te-LAWM on official OGBench tasks, keeping the low-level executor and compute budgets matched.
8. Report raw primitive interactions, telemetry volume, FLOPs, latency, and memory, not just attempt count.

## 7. Reproduction

Run:

    python3 scripts/competing_risks_handoff_benchmark.py --seed-start 20261218 --seeds 20 --attempts 800 --test-episodes 3000 --horizon 16 --out /tmp/rtl-competing-risks-results.json

The script uses only the Python standard library and stores per-seed outputs plus paired differences and confidence intervals.

## 8. Related work and positioning

- ExAbs-JEPA already learns deployed-controller waypoint achievability with right-censored attempts and a discrete-time survival model. This pilot does not claim survival learning, censor handling, or controller-conditioned waypoint success as novel. See https://arxiv.org/abs/2612.07358.
- Te-LAWM already addresses temporally extended latent actions and long-horizon stitching. See https://arxiv.org/abs/2612.20272.
- The 2026 competing-risks benchmarking framework emphasizes calibration, discrimination, overall prediction error, and utility—not just one headline metric. See https://arxiv.org/abs/2608.00271.
- OGBench provides 8 environment types and 85 datasets for offline goal-conditioned RL, with stitching, long-horizon reasoning, and stochasticity challenges. RTL should move from this finite pilot to official PointMaze/AntMaze and manipulation tasks only after the controlled Markov tests are robust. See https://proceedings.iclr.cc/paper_files/paper/2025/hash/ecd92623ac899357312aaa8915853699-Abstract-Conference.html.

The narrow RTL research thesis remains: a typed, versioned multi-destination handoff law that preserves destination, raw duration, and non-arrival mass, and composes across frame transitions with explicit assumptions and compatible error contracts. This pilot supports further testing of that thesis; it does not establish state-of-the-art performance.
