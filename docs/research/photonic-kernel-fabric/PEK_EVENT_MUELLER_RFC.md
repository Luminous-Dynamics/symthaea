# Photonic Kernel Fabric: PEK / Event-Mueller research

**Status:** research proposal and synthetic E80–E86 experiments only. No physical event-camera or polarimeter qualification is claimed.

## Purpose and ownership

Investigate event-based Mueller estimation, polarimetric event kernels and uncertainty-aware representation selection.

- **Symthaea:** representation semantics, HDC/kernel selection, task-level composition and uncertainty-aware routing.
- **Symtropy:** deterministic optical forward models, event waveform generation, Mueller physicality, numerical cross-validation and model-adequacy evidence. Do not add a renderer.
- **Mycelix:** instrument identity, dataset provenance, calibration custody, versioned evidence receipts and authorization.
- **Photonic Kernel Fabric / Boundaryless:** backend comparison and fail-closed admission.

The existing `physics/optics.rs` is exploratory. This proposal does not promote it to a qualified physical-computing API or change public exports.

## Prior art and novelty boundary

1. Maeda, Moon and Baek, *Event Ellipsometer* (CVPR 2025), already demonstrates event-based Mueller-matrix video at 30 fps using rotating quarter-wave plates, linear polarizers and an event camera. The paper reports 0.045 MSE on samples with known Mueller matrices. [Paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Maeda_Event_Ellipsometer_Event-based_Mueller-Matrix_Video_Imaging_CVPR_2025_paper.pdf).
2. Yu et al., *Active Hyperspectral Imaging Using an Event Camera* (CVPR 2025), already derives the general event-threshold/null-measurement construction for consecutive event observations. The generic null-measurement algebra is not claimed as novel here. [Paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Yu_Active_Hyperspectral_Imaging_Using_an_Event_Camera_CVPR_2025_paper.pdf).

The specific research question is narrower: calibrate asymmetric/time-varying ON/OFF thresholds independently, invalidate lost-predecessor constraints, enforce physical Mueller validity, retain absolute scale through an explicit anchor, and identify state changes before combining constraints from different materials.

## Measurement model

The Event Ellipsometer model writes intensity as `I(t) = A(t) m`, where `m = vec(M)` is the row-major 16-vector Mueller matrix. Two entries in its printed Eq. (3) appear inconsistent with its own derivative Eq. (5); differentiating the row supports these corrections:

- `A[4] = alpha3^2` (printed Eq. (3) shows `alpha2^2`);
- `A[9] = alpha1^2 * alpha3 * alpha4` (printed Eq. (3) shows `alpha2^2 * alpha3 * alpha4`).

This is a mathematical consistency audit, not a claim that the paper's experimental findings are invalid. A finite-difference regression test accompanies the corrected implementation.

For an ideal event threshold with polarity `p_k` and contrast `C_p`, consecutive sensor-reference events satisfy:

`log I(t_k) - log I(t_{k-1}) = p_k C_p`.

Substitution yields:

`[A(t_k) - exp(p_k C_p) A(t_{k-1})] m = 0`.

This requires a stable Mueller state during the pair, correct timestamps/modulator angles, known threshold, and a valid predecessor reference. The equation is scale-invariant; an intensity keyframe or independent monitor is required to recover absolute scale.

## Fail-closed event semantics

- Preserve monotonic device event IDs and the actual predecessor/reference ID.
- If an event is lost, invalidate the next pair whose predecessor is missing. Never pair against the previous *received* event or pretend the sensor reference reset.
- Calibrate ON and OFF thresholds separately using an independent known standard.
- Track per-pixel/channel calibration age and drift; stale or unknown calibration invalidates the estimate or routes to a qualified fallback.
- Segment scene/material changes before pooling event constraints across states.
- Enforce Mueller physical validity (e.g. positive-semidefinite Cloude/coherency representation); report residuals before and after projection.
- Preserve intensity scale using an explicit keyframe/monitor.

## Synthetic E80–E86 results

| Experiment | Result | Interpretation |
|---|---:|---|
| E80 derivative identity | max finite-difference error 3.77e-7 | Corrected row derivative passes numeric identity check. |
| E81 exact event constraints | 410 events; relative vector error 4.47e-7 | Ideal threshold model recovers a physically constructed diagonal depolarizer. |
| E82 packet loss + timestamp quantization | 8% drop setting; 2 μs quantization; relative error 1.24e-4 | Broken predecessor pairs are excluded. |
| E83 independent ON/OFF calibration | error 0.0685 → 0.00600 | About 11.4× lower error under the same declared synthetic drift profile. |
| E84 held-out change detection | sensitivity 89%; specificity 94% | Frozen threshold selected on a separate 300-sequence stable development set at 5% empirical FPR. |
| E85 shifted change detection | sensitivity 66%; specificity 98% | Distribution shift reduces sensitivity; uncertainty/abstention is necessary. |
| E86 admission | no_safe_backend | Expected: no photonic or digital profile has a complete measured system boundary. |

All E80–E86 values are synthetic. E81/E83 use diagonal depolarizers with nonnegative Pauli-mixture weights, not measured materials or general Mueller matrices. E84/E85 are 16-component time-series proxies, not full event-Mueller image reconstructions.

## Qualification benchmark

A physical qualification must report:

1. Forward-model and derivative correctness.
2. Mueller matrix / Stokes reconstruction error and scale recovery.
3. Coherency PSD violation and physicality-projection effects.
4. Event count, valid constraint count, keyframe+event traffic and packet-loss recovery.
5. ON/OFF threshold mismatch, per-pixel spread, calibration ageing, cross-session and cross-device transfer.
6. Unknown change points, multiple transitions, occlusion, motion and mixed pixels.
7. Shot/read noise, background, saturation, refractory period, timestamp jitter, hot/dead pixels and illumination drift.
8. Complete wall-plug power and p50/p95/p99 latency including optics, motors, source, sensor, monitor, host, link, calibration and verification.
9. Matched frame Mueller, published Event Ellipsometer, event-threshold solver and digital-fallback baselines on the same captures.
10. Risk-coverage and false-acceptance for unknown/transition pixels.

Do not claim energy or latency superiority from event-byte proxies. No photonic backend should be admitted without measured end-to-end evidence.

## Stop conditions

Do not claim physical optical advantage or real-time suitability until hardware captures and complete system measurements exist. Do not present generic event-null algebra as novel. Do not combine event constraints across unknown scene changes. Synthetic threshold or power values are not hardware calibration evidence.
