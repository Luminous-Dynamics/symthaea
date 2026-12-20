# SDCB: process/sensor pole-swap input-port bridge v1

**Date:** 2026-12-20  
**Status:** authored analytic reference + frozen synthetic known answers; focused Rust 1.96 workflow passed on implementation head `d93b1e1b4ee2b4acc7021e132a3feec2851de4d7`; physical qualification remains pending  
**Parent:** SDCB v2 issue #13691  
**Base reference:** Active Science v2 PR #13780  
**Composed challenge:** instrument-response work #14002/#14003 and pole-swap decision adapter #14243  
**Source:** scripts/research/sdcb_pole_swap_input_port_bridge.rs  
**Known answers:** docs/research/SDCB_POLE_SWAP_INPUT_PORT_BRIDGE_V1.json

## 1. Why this bridge matters

Active Science v2 separates observability, excitation, mechanism identifiability, decision value and evidence validity. The instrument-response work adds a harder causal ambiguity: a physical-process pole and a sensor-response pole can be exchanged while preserving the complete passive single-channel output law.

The missing executable bridge is an explicit distinction between two intervention ports:

- **Upstream measurand input:** excitation passes through both the physical process and the instrument response.
- **Sensor-inlet calibration input:** a traceable test stimulus bypasses the unknown process dynamics and enters at the sensor inlet.

An upstream command is not automatically a discriminating experiment. In the exact pole-swap fixture below, every upstream input sequence is non-identifying. A sensor-inlet step is discriminating.

This composes with existing reference and response-kernel owners; it does not introduce a new policy, planner, Gaussian likelihood engine or evidence authority.

## 2. Exact known-answer construction

Use the two-state cascade

\[
x_{k+1}=a x_k+(1-a)u_k,\qquad
z_{k+1}=(1-d)x_k+d z_k,\qquad y_k=z_k,
\]

where \(a\) is physical-process retention and \(d\) is sensor-response retention.

Two worlds are frozen:

| World | Physical retention \(a\) | Sensor retention \(d\) | Interpretation |
|---|---:|---:|---|
| A | 1/2 | 1/4 | faster process, slower sensor |
| B | 1/4 | 1/2 | slower process, faster sensor |

For zero initial state and an upstream input, both realizations have the same transfer function:

\[
H_{\mathrm{up}}(q)=
\frac{(1-a)(1-d)q^{-2}}
{(1-aq^{-1})(1-dq^{-1})}
=
\frac{(3/8)q^{-2}}{1-(3/4)q^{-1}+(1/8)q^{-2}}.
\]

The expression is invariant under exchanging \(a\) and \(d\). Thus no upstream command waveform, however rich, can identify which pole belongs to the process and which belongs to the sensor in this declared model.

The two-state upstream realizations are individually observable from the output: each has observability rank 2. This is the intended negative control: **state observability is not parameter or mechanism identifiability**. Under the inlet-only experiment the process state is deliberately disconnected, so the two-state observability rank falls to 1; the calibration experiment is meant to identify the sensor response, not recover the isolated process state.

For the sensor-inlet calibration port, the process-to-sensor coupling is removed. Its matrix is block diagonal:

\[
A_{\mathrm{inlet}}=\begin{bmatrix}a&0\\0&d\end{bmatrix},
\qquad
B_{\mathrm{inlet}}=\begin{bmatrix}0\\1-d\end{bmatrix},
\qquad C=\begin{bmatrix}0&1\end{bmatrix}.
\]

The process state may still evolve autonomously, but it cannot influence the sensor output. In particular, the sensor-inlet trace is invariant to a nonzero initial process state. The sensor dynamics are

\[
z_{k+1}=d z_k+(1-d)v_k,
\]

so the response transfer is

\[
H_{\mathrm{inlet}}(q)=
\frac{(1-d)q^{-1}}{1-dq^{-1}}.
\]

It differs between the two worlds. A unit inlet step yields:

- World A: [0, 3/4, 3/16, 3/64]
- World B: [0, 1/2, 1/4, 1/8]

The first post-step separation is 1/4.

## 3. Bounded-noise result

The fixture declares a deterministic absolute observation-noise bound

\[
\delta=1/64.
\]

The reused Active Science v2 maximin margin is the largest timewise trace separation for the only model pair, less \(2\delta\):

| Port / offer | Pair separation | Robust margin | Correct disposition |
|---|---:|---:|---|
| Passive / zero control | 0 | -1/32 | preserve both worlds |
| Upstream unit pulse | 0 for all times | -1/32 | abstain; do not claim a pole assignment |
| Sensor-inlet unit step | 1/4 | 7/32 | select; receipt resolves the two worlds |

All resource values are explicit componentwise challenge units: query, experiment and measurement. The fixture does not scalarize them or interpret them as physical cost units.

## 4. Executable reference and tests

The bridge imports the existing Active Science v2 reference and uses its actual validation, trace, maximin, budget, receipt and candidate-consistency functions.

The eight new Rust tests cover:

1. 128 bounded dyadic upstream input sequences with exactly matching output traces after pole swap;
2. full state observability in both worlds despite upstream non-identification;
3. both worlds remaining compatible under bounded-noise upstream receipts across 128 world/seed cases;
4. exact sensor-inlet traces and the 7/32 robust separation margin, including a nonzero initial process-state control that must not leak through the inlet port;
5. correct unique model recovery across 256 sensor-inlet world/seed cases;
6. componentwise measurement-budget enforcement and abstention;
7. rejection of a receipt rebound between input-port campaigns;
8. zero-control rejection as a non-discriminating offer.

Run locally with:

~~~bash
bash scripts/research/run_sdcb_pole_swap_input_port_bridge_tests.sh
~~~

The focused Rust 1.96 workflow has been extended to format and compile the bridge with warnings denied, then execute both the existing Active Science v2 tests and the new bridge tests.

## 5. Competitive implications and targets

This benchmark family belongs in the matched SDCB selector tournament, not as an isolated toy win.

**Hard invariants**

- Zero false unique process/sensor pole assignments on exact upstream-equivalence episodes.
- 100% correct equivalence-class retention on the frozen upstream known answers.
- 100% correct identification on this deterministic inlet known-answer fixture.
- Zero candidate-state mutation on stale, misbound or unauthorized receipts.
- Zero budget overruns, including repeats and recovery.
- No experiment when the available offer cannot change the declared decision or resolve the requested mechanism.

**Proposed noisy/held-out acceptance goals (not measured results)**

- At nominal 95% set coverage, empirical true-model coverage in the 93–97% band on preregistered noisy held-out families; publish worst-family and lower-tail coverage.
- Zero false-unique claims on exact-equivalence controls, including unseen pole values and alternative upstream waveforms.
- At least 95% selective mechanism accuracy at no less than 80% claim coverage on identifiable held-out episodes; report the full risk–coverage curve.
- At most 5% normalized regret against the existing exact small-world policy oracle, reusing #13567 / #13571 rather than building another planner.
- At matched terminal decision loss and full componentwise budget, target at least 10% fewer reference measurements than the strongest admissible non-adaptive baseline. Require paired, task-family-level uncertainty and publish all failed and unresolved episodes.

These are project targets, not field standards, measured performance or claims of superiority over SOTA.

## 6. Next challenge ladder

The two-world fixture is a structural control, not a complete physical model. Expand only after the exact reference passes:

1. Unequal but close pole rates; report how the intervention margin collapses as the poles approach one another.
2. Uncertain response calibration and bounded delay; preserve an explicit unresolved region where the inlet intervention is insufficient.
3. Multiple channels with shared standards, environmental common causes and device-local drift.
4. Multi-fidelity interventions: passive observation, upstream excitation, sensor-inlet reference, independent measurand reference and replicated calibration.
5. Held-out nonlinear/path-dependent response families; do not silently force hysteresis into a first-order kernel.
6. Delayed, missing and selectively available observations; compare online conformal methods under their exact assumptions.
7. Prospective read-only shadow validation with traceable inlet excitation and independently characterized reference equipment.

Use existing owners: #14002/#14003 for response operators, #14359/#14360 for drift and evidence-dependence controls, #13567 for sequential decision value, #13739 for selector tournament, #13805 for evidence integrity and #11171 for production integration.

## 7. December 2026 literature refresh

- Kohan, Martcheva and Tuncer, “Can dynamical systems be uniquely identified from time-series data?” (arXiv:2612.22495, 10 Dec 2026). Different sparse models can produce identical or near-identical observed dynamics; a noisy oscillator example agrees on the observed orbit while differing away from it. SDCB should score trajectory prediction separately from off-support/intervention model recovery: https://arxiv.org/abs/2612.22495
- “Examining the impact of forcing function inputs on structural identifiability” (Mathematical Biosciences 402, Dec 2026, 109814). This supports treating intervention location and input-path scope as benchmark variables: https://doi.org/10.1016/j.mbs.2026.109814
- Asiaee, Aryan and Long, “Partial Causal Structure Learning for Valid Selective Conformal Inference under Interventions” (UAI 2026 / PMLR 337). If a learned calibration subset includes interventions that affect the target, coverage can degrade. Preserve intervention ancestry and calibration-domain eligibility: https://proceedings.mlr.press/v337/asiaee26b.html
- Jun and Ohn, “Online conformal inference with retrospective adjustment for faster adaptation to distribution shift” (Pattern Recognition, Dec 2026, 114406). The paper reports near-nominal long-run coverage and up to approximately 30% narrower intervals on its tasks. Retrospective adjustment must not rewrite what was available at an earlier decision time: https://doi.org/10.1016/j.patcog.2026.114406
- Jin, “Calibration Inputs and Observation Availability in Graph Reinforcement Learning for Sensor Scheduling and Field Reconstruction” (Sensors 2026, 26(24), 7806). The study reports 95.02% pooled interval coverage alongside 73.59% coverage at one site. SDCB should report worst-site/device coverage, delayed/provisional data support and age-of-information separately from pooled error: https://doi.org/10.3390/s26247806
- Mareis and Drton, “Cost-Aware Optimized Front-Door Experimental Design” (CLeaR 2026 / PMLR 323). Its linear front-door setting reports efficiency gains from cost-aware partial measurement. Include a cost-aware partial-measurement comparator, but do not transfer its effect sizes to SDCB: https://proceedings.mlr.press/v323/mareis26a.html

## 8. Claim ceiling

The fixture is synthetic and finite. The algebraic transfer identity is exact for the stated discrete-time cascade and zero initial state. Rust tests compiled and passed in hosted run #50639805702 (30 standalone Active Science tests and 38 tests in the combined bridge binary, including the eight new bridge cases). No stochastic coverage theorem, traceable calibration, physical sensor experiment, industrial transfer, production integration or SOTA improvement is claimed.


## 9. Independent exact verifier and near-equivalence frontier

The repository now includes scripts/research/validate_sdcb_pole_swap_input_port_bridge.py. It uses only Python's standard library and Fraction arithmetic; it does not import the Rust reference.

Run it with:

~~~bash
python3 scripts/research/validate_sdcb_pole_swap_input_port_bridge.py
~~~

The verifier checks the transfer-function coefficient identity, rank-two observability, exact traces, 128 deterministic dyadic upstream waveforms, 512 bounded-noise candidate-set cases, and the sensor-inlet pole-gap frontier. Its expected result is stored in the fixture JSON.

For a first-order sensor inlet step, the maximum separation across the step-response sequence equals the absolute pole gap in this frozen family. With delta=1/64, the exact frontier is:

| Pole gap | Pair separation | Margin after 2 delta | Disposition |
|---:|---:|---:|---|
| 1/4 | 1/4 | 7/32 | SEPARATED |
| 1/16 | 1/16 | 1/32 | SEPARATED |
| 1/32 | 1/32 | 0 | BOUNDARY; do not claim unique |
| 1/64 | 1/64 | -1/64 | OVERLAP |

This changes the benchmark from a single easy positive control into a small practical-identifiability frontier. It makes the decision boundary explicit: a zero margin is not a successful separation. The frontier is analytic for this declared first-order family; it is not a stochastic confidence interval or a universal sensor-response bound.

The focused Rust workflow runs this independent verifier before Rust formatting, compilation and reference tests. The committed verifier passed in hosted run #50639805702, as did formatting, warnings-denied Rust compilation and the base/bridge test suites. That run's exact implementation head is `d93b1e1b4ee2b4acc7021e132a3feec2851de4d7`; no physical or production qualification follows from it.


## 10. Industry comparison and conformance strategy

SDCB should compare against standards and industry practice without claiming that a synthetic identifiability benchmark replaces a regulatory or metrology qualification.

### Established baselines

| Reference | Scope and current practice | What it does not establish by itself | SDCB use |
|---|---|---|---|
| US EPA air-sensor protocols | Voluntary base field testing and enhanced laboratory testing for non-regulatory supplemental/informational monitoring; recommends at least three identical sensors tested together, at least 30 consecutive field days, and 20–30 laboratory data points or three consecutive hours per test; recommends FRM/FEM reference monitors and explicit siting conditions | EPA says the protocols are not certification or endorsement and do not authorize regulatory use without applicable regulatory requirements | Reproduce the protocol-native metrics as a matched sensor track; retain unit-level and site-level results, missingness, maintenance and adverse-event records |
| CEN/TS 17660-2:2024 | Performance classification for low-cost PM10/PM2.5 sensor systems at fixed ambient-air sites under prescribed test conditions | The scope states that classification does not guarantee performance at different locations or meteorological climates, does not assess long-term stability by itself, and applies to individual systems rather than network-wide behavior | Add cross-site, climate, aging and network-transfer holdouts instead of treating fixed-site classification as universal qualification |
| NIST metrological traceability policy / VIM definition | Traceability is a property of a measurement result connected to a reference by a documented, unbroken chain of calibrations, each contributing uncertainty | A calibrated instrument or calibration certificate alone does not automatically make every downstream measurement result traceable | Make calibration ancestry, uncertainty at each link, reference identity, epoch, method and measurand part of physical-evidence admission |

Primary references:

- EPA FAQ and protocol scope: https://www.epa.gov/air-sensor-toolbox/frequently-asked-questions-reports-air-sensor-performance-testing-protocols
- EPA performance targets and testing protocols: https://www.epa.gov/air-sensor-toolbox/air-sensor-performance-targets-and-testing-protocols
- BSI listing / scope for PD CEN/TS 17660-2:2024: https://knowledge.bsigroup.com/products/air-quality-performance-evaluation-of-air-quality-sensor-systems-particulate-matter-in-ambient-air
- NIST, Metrological Traceability: Frequently Asked Questions and NIST Policy: https://www.nist.gov/metrology/metrological-traceability

### The defensible SDCB advantage

The competitive claim should not be “we have a stricter single accuracy number.” Existing programmes already provide useful application-specific test recipes and classification. The SDCB opportunity is to add an auditable *causal and epistemic layer* around those measurements:

1. **Identify what cannot be identified.** Separate state observability, parameter identifiability, practical separability at finite noise, and decision sufficiency. Exact pole-swap twins are mandatory negative controls.
2. **Choose the intervention that resolves the ambiguity.** Distinguish upstream excitation, sensor-inlet calibration, independent measurand reference and passive observation. Record why each offer can or cannot separate surviving hypotheses.
3. **Prove transfer rather than assume it.** Hold out whole sites, devices, climates, seasons, response families and calibration epochs. Report worst-site/device coverage and lower-tail error, not only pooled averages.
4. **Treat dependence as an experimental variable.** Shared reference instruments, standards, operators, firmware and environmental exposures can make nominally separate observations dependent. Record their ancestry and common-cause domains.
5. **Keep live decisions temporally honest.** Preserve the exact data cutoff and evidence set available when a decision was made. Retrospective recalibration may improve future estimates, but must not silently rewrite the historical information set or the action justified at that time.
6. **Account for total acquisition cost.** Report query, experiment, measurement, reference-lab, compute, energy, wall-clock and reviewer effort separately. Compare equal-measurement-budget and equal-total-cost tracks; do not convert all costs into a scalar without owner-approved weights.
7. **Make every physical claim reproducible.** Bind raw observations, calibration certificates, uncertainty budgets, reference ancestry, maintenance, invalidation reasons, processing code and final decision to immutable evidence receipts.

### Proposed benchmark targets beyond conformance

These are SDCB project targets, not EPA/CEN/NIST requirements and not achieved results:

- Reproduce the applicable standard-native protocol and report every denominator before claiming improvement.
- Zero false-unique mechanism assignments on exact-equivalence and pole-swap controls.
- For nominal 95% held-out coverage tracks, target 93–97% coverage **at each preregistered site/device stratum**, with worst-stratum results and task-family confidence intervals; pooled coverage alone is insufficient.
- On identifiable held-out episodes, target at least 95% selective mechanism accuracy at at least 80% claim coverage, while publishing the full risk–coverage curve and abstention reasons.
- At matched terminal decision loss, target at least 10% fewer reference measurements than the strongest admissible non-adaptive baseline, with paired task-family uncertainty.
- Require zero accepted stale, misbound, unauthorized or non-traceable physical evidence transitions, and zero state mutation when evidence is rejected.

The ordering matters: reproduce the existing industry baseline first; add causal identifiability and evidence provenance second; claim superiority only after paired, held-out and independently reproducible evaluations. SDCB should be positioned as a qualification and decision-evidence layer that complements domain standards, not as a substitute for them.
