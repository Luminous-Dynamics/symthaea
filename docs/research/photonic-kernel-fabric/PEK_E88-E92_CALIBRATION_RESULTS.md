# PEK E88–E92: physical Mueller ensemble and calibration architecture

**Evidence class:** synthetic software experiments only. No physical event camera, Mueller polarimeter, waveplate, optical bench or wall-plug energy measurement was used.

## E88 — multi-pixel threshold calibration

Six pixels have independent ON/OFF threshold scales and share a time-varying threshold shape. A separate known standard is used for calibration; target capture uses independent event seeds.

One six-pixel run:
- pooled global calibration relative Mueller error: 0.04373
- shared time-varying ON/OFF curve × pixel-specific scale: 0.008009
- full per-pixel time curves: 0.008024

E88b repeats five independent threshold-profile seeds:
- pooled global median error: 0.04436 (mean 0.04432, p95 0.05227)
- low-rank median error: 0.008264 (mean 0.008318, p95 0.008642)
- full per-pixel median error: 0.008222 (mean 0.008344, p95 0.008857)

In this synthetic family, the low-rank calibration is within approximately 0.6% of the full per-pixel median error. Calibration exposure, compute, latency and energy savings have not been measured.

## E89 — physically diverse Mueller ensemble

24 non-diagonal Mueller targets were constructed from one to four contractive Jones/Kraus operators, ensuring complete positivity of the simulated polarization map by construction.

- completed: 24/24; failed: 0
- median relative Mueller error: 2.716e-6
- p95: 4.957e-6
- maximum: 6.928e-6

This is ideal event-threshold recovery with known per-event threshold, exact modulation angles and no event loss or detector noise. It is not a measured-material distribution.

## E90 — joint stress

16 Kraus-derived targets; independent-standard ON/OFF calibration; 18% threshold drift; 8% lognormal threshold scale jitter; 8e-5 log-intensity read-noise sigma; 2% packet loss; 2 μs timestamp quantization.

- completed: 16/16; failed: 0
- median error: 0.01234
- p95: 0.02284
- maximum: 0.02406

Calibration and target captures share the same synthetic per-pixel threshold profile. Cross-profile transfer is tested in E91.

## E91 — calibration profile transfer

Eight independent target cases on a new synthetic instrument threshold profile, four pixels per case. Stale reference profiles compared with a fresh independent standard under the target profile.

| Calibration | Median relative error | p95 |
|---|---:|---:|
| Stale per-pixel | 0.07761 | 0.12191 |
| Stale low-rank | 0.07761 | 0.12193 |
| Fresh per-pixel | 0.01595 | 0.02258 |
| Fresh low-rank | 0.01593 | 0.02256 |

This supports binding calibration to device/profile identity and freshness. It does not characterize any named sensor or real cross-device distribution.

## E92 — heterogeneous per-pixel temporal drift

Eight cases, four pixels per case, independently sampled ON and OFF temporal drift rates.

| Strategy | Median error | Mean error | p95 |
|---|---:|---:|---:|
| Pooled global | 0.02619 | 0.02895 | 0.04741 |
| Rank-1 shared shape × pixel scale | 0.01296 | 0.01366 | 0.02203 |
| Per-pixel linear | 0.01373 | 0.01339 | 0.02005 |
| Per-pixel four-bin | 0.01373 | 0.01407 | 0.02219 |

The rank-1 model remains competitive within this synthetic family. Use held-out residuals to trigger model-rank escalation or abstention; do not assume the rank-1 structure is universal.

## Architecture implication

Candidate threshold field:

`C[p, polarity, t] = scale[p, polarity] * shared_curve[polarity, t] + residual[p, polarity, t]`

Accept the low-rank model only while independent-standard residuals stay inside a frozen operating envelope. Calibration receipts should bind instrument identity, optics/channel, firmware, standard, threshold maps, time, environment, uncertainty and expiry/freshness. On profile mismatch or stale calibration, reacquire a standard or abstain.

## Prior-art and evidence boundary

The generic event-threshold/null-measurement construction is prior art in event-based hyperspectral imaging (Yu et al., CVPR 2025). The Event Ellipsometer (Maeda et al., CVPR 2025) already demonstrates event-based Mueller video. This work does not claim those generic principles as new. The proposed contribution is in Mueller-specific calibration, physicality, event predecessor custody, scene-change handling, instrument-bound evidence and measured qualification.

All E88–E92 values are synthetic. No hardware superiority, energy, latency or SOTA win is claimed. The complete 15-component energy boundary remains unmeasured and the backend admission policy remains fail-closed.
