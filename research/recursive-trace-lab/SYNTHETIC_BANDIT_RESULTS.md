# Piecewise-stationary observer-frame bandit benchmark

**Status: exploratory benchmark, v0.1.** This is a controlled two-arm non-stationary bandit experiment, not a full hierarchical-RL benchmark and not evidence of SOTA performance.

## 1. Why this benchmark exists

The earlier Switching Frame Lab coupled frame choice to the raw process trajectory. That is useful for the full problem, but it makes it harder to isolate the frame-selection controller. This companion experiment pre-generates a counterfactual observation stream for each frame using independent random streams. At every decision block, a controller sees only the sampled feedback for the frame it selected.

This gives us a clean piecewise-stationary two-arm bandit problem while retaining trace-derived frame costs.

## 2. Environment

The underlying four-state Markov process uses the same two regimes and frames as `SYNTHETIC_RESULTS.md`:

- Frame A: states {0, 1}
- Frame B: states {2, 3}
- Two regimes alternate every 10 decision blocks.
- Each arm supplies 30 sampled first-return transitions per block.
- The simulator precomputes independent arm streams for each seed; policy RNG is separate.
- 60 seeds, 200 blocks per seed.

For the visible-event objective, an arm's block cost is average ideal predictive log loss (bits) under its exact trace kernel. For the raw-time objective, block cost is total log loss divided by total raw transitions. The expected objective-specific arm means are computed from the exact trace kernels and expected first-return durations.

## 3. Controllers

- Fixed A / Fixed B.
- Uniform random selection.
- Oracle selector that knows the hidden regime (upper-bound reference).
- Sliding-window UCB (windows 5, 10, 20, 40).
- Discounted UCB (discount 0.90, 0.95, 0.98).
- A transparent change-detect + sliding-window UCB heuristic (two threshold settings). It monitors increases in the selected arm's loss, resets its arm histories on detection, and probes the other frame. This is **not** claimed to be an exact implementation of a named published CUSUM-UCB algorithm.

The standard non-stationary bandit literature includes sliding-window and discounted UCB variants for changing reward distributions. This benchmark uses those as generic selection baselines, not as a complete survey of bandit methods.

## 4. Observed results

### Objective: log loss per visible return

| Method | Realized cost | Dynamic regret | Switches | Raw transitions / visible return |
|---|---:|---:|---:|---:|
| Fixed A | 0.43761 | 0.37774 | 0.00 | 26.009 |
| Fixed B | 0.43615 | 0.37774 | 1.00 | 26.167 |
| Random | 0.43039 | 0.37214 | 100.50 | 25.827 |
| Oracle | 0.05862 | 0.00000 | 19.00 | 1.021 |
| SW-UCB 5 | 0.46458 | 0.40507 | 14.57 | 27.954 |
| SW-UCB 10 | 0.48069 | 0.42043 | 31.55 | 29.050 |
| SW-UCB 20 | 0.42155 | 0.36307 | 43.72 | 25.172 |
| SW-UCB 40 | 0.41253 | 0.35394 | 79.23 | 24.469 |
| Discounted UCB 0.90 | 0.43609 | 0.37749 | 198.43 | 26.011 |
| Discounted UCB 0.95 | 0.41728 | 0.35766 | 181.02 | 24.730 |
| Discounted UCB 0.98 | **0.38837** | **0.32801** | 171.60 | 22.857 |
| Change-detect SW-UCB (0.02, 0.50) | 0.39409 | 0.33481 | 178.15 | 23.184 |
| Change-detect SW-UCB (0.002, 0.025) | 0.37402 | 0.31516 | 161.22 | 21.947 |

### Objective: log loss per raw transition

| Method | Realized cost | Dynamic regret | Switches | Raw transitions / visible return |
|---|---:|---:|---:|---:|
| Fixed A | 0.03612 | 0.02035 | 0.00 | 26.009 |
| Fixed B | 0.03638 | 0.02035 | 1.00 | 26.167 |
| Random | 0.03549 | 0.02065 | 100.50 | 25.827 |
| Oracle | 0.01736 | 0.00000 | 20.00 | 51.156 |
| SW-UCB 5 | 0.03635 | 0.02047 | 14.70 | 25.951 |
| SW-UCB 10 | 0.03587 | 0.02039 | 24.40 | 26.071 |
| SW-UCB 20 | **0.03491** | **0.02012** | 42.88 | 26.334 |
| SW-UCB 40 | 0.03572 | 0.02014 | 81.03 | 26.327 |
| Discounted UCB 0.90 | 0.03594 | 0.02035 | 199.00 | 26.033 |
| Discounted UCB 0.95 | 0.03607 | 0.02035 | 198.95 | 25.996 |
| Discounted UCB 0.98 | 0.03578 | 0.02035 | 198.38 | 26.029 |
| Change-detect SW-UCB (0.02, 0.50) | 0.03504 | 0.02006 | 54.75 | 26.387 |
| Change-detect SW-UCB (0.002, 0.025) | 0.03497 | 0.01930 | 181.40 | 27.319 |

## 5. Interpretation

1. **The objective changes the oracle.** The visible-event oracle chooses the frame with lower uncertainty per observed return. The raw-time oracle chooses the frame with lower information loss per underlying transition, often preferring a much slower-return frame. These are genuinely different optimization problems.
2. **Generic bandit exploration is not enough.** Sliding-window and discounted UCB improve some mean costs slightly, but the more aggressive variants switch on most blocks and still retain substantial dynamic regret.
3. **Switching must have a price.** This experiment intentionally omits explicit first-hit handoff duration and frame-switch cost. The full Switching Frame Lab accounts for raw handoff steps. Adding these costs is likely to change the controller ranking.
4. **Oracle results are not deployable.** The oracle knows the hidden regime and is included only as a lower-bound reference for the chosen objective.
5. **Hyperparameters are exploratory.** The displayed thresholds and windows were screened on this synthetic fixture, not selected on a separate validation suite. Do not treat the best row as an unbiased estimate of general performance.

## 6. Research implications

The next controller should combine:
- a principled non-stationary bandit or change-point model;
- confidence-aware observation-frame scoring;
- an explicit handoff kernel and duration distribution;
- switching penalties or constrained minimum dwell time;
- a value-of-information term for gathering evidence about candidate frames;
- regret guarantees under stated piecewise-stationary assumptions, if achievable.

The strongest potential contribution is not another bandit rule. It is an **observer-selection controller whose actions change the statistical process being sampled**, with formally defined handoff semantics and explicit information/time costs. This benchmark isolates the simpler selection subproblem; the full problem must be tested separately.

## 7. Reproduction

```bash
python3 scripts/piecewise_stationary_frame_bandits.py
```

The script uses only the Python standard library and fixed seeds. Results were executed locally on the recorded configuration (60 seeds, 200 blocks, 30 visible-return samples per block). Rust compilation is not relevant to this Python benchmark; it does not validate the Rust crate.
