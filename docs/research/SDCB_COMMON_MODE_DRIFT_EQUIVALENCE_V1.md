# SDCB common-mode drift and multi-fault identifiability fixture v1

**Status:** exact-integer Rust reference authored; not compiled, run or CI-qualified. Synthetic finite trajectories only.

## 1. Why this fixture exists

A cross-sensor residual alarm establishes inconsistency with a learned relationship. It does not automatically identify which physical component changed.

Sivakumar et al. (Sensors, 6 November 2026; DOI 10.3390/s26217016) evaluated cross-sensor residual prediction with Z-score, CUSUM, EWMA and rolling-mean detectors on five multimodal devices at two sites. The authors explicitly limit the inference: the monitor detects cross-sensor inconsistency rather than isolating a faulty sensor. Their injected faults are gradual additive bias; abrupt, gain, noise, stuck-at/intermittent and concurrent faults are not in that evaluated model. The dataset is not openly archived.

This SDCB fixture freezes two exact integer equivalence pairs to stop residual evidence from becoming unsupported causal attribution.

## 2. Challenge A — process/common-environment shift vs common sensor-mode drift

For each channel i, let the known positive gain be g_i and the baseline measurand path be x_t. Let d be a constant episode-level shift.

**World P — physical shift:** latent measurand becomes x_t+d and sensor bias remains zero.

**World S — common sensor-mode drift:** latent measurand remains x_t and each sensor receives the same normalized offset d (raw channel offset g_i*d).

Both produce, for every channel and every time:

y_i,t = g_i (x_t + d).

The complete sensor-only observation paths are exactly equal, not merely close in distribution. No detector can distinguish these worlds from those observations, no matter how many identical-channel samples are acquired.

The frozen fixture uses:
- latent path: [100, 110, 90, 105];
- shift: 5;
- channel gains: [2, 3, 5];
- identical sensor path in both worlds:
  - [210, 315, 525]
  - [230, 345, 575]
  - [190, 285, 475]
  - [220, 330, 550]

**Required disposition:** observational equivalence / causal attribution UNKNOWN.

## 3. Independent-reference positive control and its uncertainty limit

A separate reference observes x_t with one persistent episode offset b in [-B,+B]. Because b is constant over the episode, this is not re-drawn independently at every time point.

The reference-path families in the two worlds differ by d. They overlap exactly when:

|d| <= 2B.

For d=5:
- B=1: the two reference-path families are disjoint; the reference can break the equivalence under this fixture.
- B=3: the families overlap; the reference is insufficient for guaranteed causal distinction.

This is a structural set-overlap result for a scalar persistent additive offset. It is not a full reference-chain model; covariance, nonlinear response, time-varying drift and traceability provenance remain owned by the wider SDCB measurement architecture.

## 4. Challenge B — two-fault vs one-fault localization ambiguity

For three channels, the same raw observations can have two explanations:

- World A: latent x, sensor offsets [+d,+d,0] (two faulty channels).
- World B: latent x+d, sensor offsets [0,0,-d] (one faulty channel).

Both yield normalized values [x+d,x+d,x], and therefore exactly the same gain-scaled raw observations for any positive channel gains.

The fixed fixture x=100, d=5, gains=[2,3,5] yields [210,315,500] in both worlds.

**Required disposition:** fault-count / source localization UNKNOWN unless the declared fault model, independent reference or intervention excludes one explanation.

This specifically rejects implicit majority-vote claims when simultaneous faults or correlated fault groups are in scope.

## 5. What this benchmark does and does not prove

It proves exact observational equivalence for the declared finite integer models. It does not prove that a real sensor network follows those equations or that any residual detector will achieve a particular detection rate.

Keep four outputs separate:
1. Detection: is the current observation inconsistent with a frozen expected relationship?
2. Localization: which sensor or component is implicated under the declared fault assumptions?
3. Causal identification: which competing structural explanation is distinguishable by available evidence/interventions?
4. Intervention recommendation: which permitted reference/calibration experiment has decision value?

An anomaly detector may pass detection and still correctly abstain on localization and causal identification.

## 6. Reuse and composition

- #13616 owns the broad causal drift diagnosis and negative-control benchmark.
- #13974 owns QUANT calibration, transfer and field protocol.
- #14359 owns these exact common-mode and multi-fault observational-equivalence known answers.
- #14000/#14001 own general validated probability numerics.
- #13805 owns evidence acceptance and provenance.
- #13567 owns adaptive decision/resource evaluation.

No new production drift detector, state-space model, statistical test library, planner or evidence ledger is introduced.

## 7. Validation ledger

- Rust tests authored: 7.
- JSON known-answer receipt: committed and fetched back.
- Independent exact-integer authoring-runtime replay: completed; all frozen equality/overlap controls reproduced.
- Rust compilation / execution: pending; Rust is unavailable in this authoring environment.
- Hosted CI / governance: pending.
- Physical sensor validation, traceable reference evidence and field transfer: not established.
- SOTA superiority: not established.
