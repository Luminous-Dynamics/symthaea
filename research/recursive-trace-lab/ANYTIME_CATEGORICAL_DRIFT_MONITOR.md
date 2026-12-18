# Anytime categorical drift monitoring for handoff certificates

**Status:** research reference monitor, 2026-12-18.
Script: \`scripts/anytime_categorical_drift_monitor.py\`.

## Purpose

A context/environment digest prevents accidental reuse of a certificate across
declared environment changes. It does not detect a physical distribution shift
when the runtime continues reporting the old digest.

This monitor compares the baseline calibration law with a live stream of
transition outcomes for the same categorical source/controller row.

## Decision rule

Let \(p_0\) be the baseline row and \(p_t\) the current row. Construct:
- a fixed-sample Dirichlet-mixture confidence set for \(p_0\);
- a time-uniform Dirichlet-mixture confidence sequence for \(p_t\).

Split the per-family error budget in two. For M predeclared monitored rows,
allocate \(\alpha/(2M)\) to each baseline and live confidence set. The
implementation converts both to conservative TV balls centred at their
empirical distributions.

If
\[
\|\hat p_0-\hat p_t\|_{\mathrm{TV}}>\rho_0+\rho_t,
\]
then the two confidence balls are disjoint, so the monitor invalidates the
current certificate and requests fresh validation.

Under the null \(p_0=p_t\), if both sets contain the common p, the triangle
inequality prevents separation. The probability of any separation at any
live sample count is therefore bounded by the sum of the two confidence-set
failure probabilities; Bonferroni over M rows controls the family-level
false-alarm probability at alpha.

This is a confidence-set intersection test, not a new change-point theorem.

## Local paired screening results

The committed script defaults to 100 paired seeds, 10,000 calibration
observations, a 10,000-observation live horizon and checks every 250
observations. Baseline law is (0.75, 0.20, 0.05). Shifts transfer mass from
the first category to the second, so the true TV shift equals the stated
amount.

A local paired implementation run produced:

| Actual TV shift | Detected by 10k live observations | Mean detection delay |
|---:|---:|---:|
| 0.000 | 0/100 | — |
| 0.025 | 0/100 | — |
| 0.050 | 53/100 | 6,868 observations |
| 0.100 | 100/100 | 1,098 observations |
| 0.200 | 100/100 | 288 observations |

No false alarms occurred in these 100 no-shift simulations, but 0/100 is not
proof of a 5% false-alarm bound. The finite-sample monitor's formal false-alarm
argument depends on the underlying mixture-martingale confidence sequence
and the stated sampling assumptions. The 0.05 shift is a difficult detection
regime: roughly half of the trials did not signal by the 10k horizon. The
system must continue using the prior certificate only while the confidence
sets overlap; at alarm, it should abstain and revalidate.

## Context digest and statistical drift are separate

- If the trusted environment/configuration or calibration-data digest changes,
  invalidate the old certificate immediately.
- If the digest remains unchanged but the observed transition row drifts,
  the statistical monitor may detect the change after enough observations.
- A matching digest does not prove stationarity.
- A non-alarm does not prove no shift; the confidence balls may still overlap.
- A shift too small relative to sampling uncertainty can remain undetected
  through the entire horizon.

## Required production gates

Measure detection power and delay at TV shifts 0.01, 0.025, 0.05, 0.10 and
0.20, and false-alarm probability under the stationary null. Report:
- family-wise false-alarm rate over all monitored rows and optional stopping;
- detection probability by 100, 500, 1k, 5k, 10k and 100k live samples;
- median/p95 detection delay conditional on detection;
- missed-drift rate, abstention rate and revalidation compute;
- task success and recovery after an alarm;
- performance under changing outcome alphabets, target definitions and
  controllers.

The row family must be fixed before monitoring, or candidate addition must
consume a separate alpha budget. Repeated environment epochs also need
epoch-level alpha allocation (e.g. the sequential-calibration schedule).

## Limitations

- The method assumes each source row produces conditionally iid categorical
  observations under its stationary transition law. This is defensible for a
  fixed Markov state/action row with independent transition innovations, but
  not for hidden history-dependent or nonstationary dynamics.
- It detects changes in the observed outcome distribution. A latent change
  that leaves this row distribution unchanged is not identified.
- The current TV-radius routine uses floating-point bisection. Use
  outward-rounded interval arithmetic before formal safety deployment.
- This monitor is a first-line guard, not a full robust-control solution.

## Comparators

Compare with:
- Kueffner et al. (2026) MDP-specific confidence sequences and direct
  reachability-value inference: https://arxiv.org/abs/2606.25797
- Howard et al. (2021) time-uniform confidence sequences:
  https://arxiv.org/abs/1810.08240
- Ryu & Wornell (ICML 2024) betting CS for bounded random vectors:
  https://proceedings.mlr.press/v235/ryu24a.html
- Suilen et al. (NeurIPS 2022) robust anytime MDP learning:
  https://proceedings.neurips.cc/paper_files/paper/2022/hash/b931c44c35ce09e942edab7003eb3daa-Abstract-Conference.html

The next step is to compare this row-law detector with MDP-value confidence
sequences and robust anytime policy updates, then test whether a hybrid can
both detect model drift and preserve destination/time/NEVER compositional
evidence.

## Stronger non-stationary baselines

The monitor's scope is detection plus fail-closed invalidation, not policy
adaptation. The confirmatory comparison must include DARLING
(arXiv:2604.16684), R-BOCPD-UCRL2 (COLT 2023), robust anytime/sliding-window
MDP learning, context-aware sim-to-real policies and N-SCORE sequential policy
comparison. Measure regret/recovery in addition to detector latency. DARLING
has piecewise-stationary dynamic-regret guarantees under stated separation
and reachability assumptions; R-BOCPD-UCRL2 directly addresses multinomial
transition streams. The monitor should not be described as a substitute.
