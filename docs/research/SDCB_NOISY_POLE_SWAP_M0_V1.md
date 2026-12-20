# SDCB noisy pole-swap M0 — finite-sample intervention evidence

**Status:** exact synthetic known-answer benchmark; Python \`Fraction\` verifier passes locally; dependency-free Rust reference authored but not compiled in this environment.  
**Parent:** #13691 active scientific intelligence; #14260 noisy intervention-law composition.  
**Composes with:** #14002/#14003 process/instrument response; #14650/#14652 input-port and pole-permutation fixtures; #14185/#14218 finite-family robust testing; #14230 nuisance trajectory contracts; #14222/#14223 composite-null induction; #13567/#13571 policy-tree authority; #13805 evidence transition authority.  
**Machine fixture:** \`docs/research/SDCB_NOISY_POLE_SWAP_M0_V1.json\`  
**Independent exact verifier:** \`scripts/research/validate_sdcb_noisy_pole_swap_m0.py\`  
**Rust reference:** \`scripts/research/sdcb_noisy_pole_swap_m0.rs\`

## 1. Paradigm shift

The structural pole-swap fixture answers **whether** an intervention changes identifiability. This M0 asks **how much noisy evidence** the intervention produces at a finite sample budget, under an explicit nuisance-family contract.

The new object is an intervention-conditioned family of complete finite trajectory laws:

\`(input port, sample budget, mechanism family, nuisance member) -> law of observed count and decision-test operating characteristics\`.

The benchmark keeps these claims separate:

1. **Structural identifiability:** what the ideal input/output map can distinguish.
2. **Finite-sample evidence:** worst-case size and power under the declared noisy law.
3. **Decision sufficiency:** whether the evidence supports a terminal choice at the required loss/risk threshold.
4. **Evidence authority:** whether the reference/calibration provenance is valid and accepted.
5. **Physical authorization:** not provided by this statistical fixture.

A sensor-inlet experiment may separate two ideal mechanisms structurally and still be \`UNDERPOWERED\` at 16 observations. The benchmark must not turn an ideal response difference into a finite-sample certificate.

## 2. Frozen M0 observation model

This is deliberately a small exact abstraction, not a sensor-physics model. For one declared channel and one fixed nuisance member, observations are conditionally iid Bernoulli with parameter \`p\`; the count \`k\` is sufficient for the complete declared binary trajectory law. The nuisance member is fixed for the whole episode.

All probabilities are exact rational numbers. The one-sided test is

\`H0: p in P0\` versus \`H1: p in P1\`,

with \`alpha = 1/20\` and minimum material power target \`4/5\`.

### Sensor-inlet channel

The finite world-conditioned families are:

- Null / World B: \`P0 = {1/4, 3/10, 7/20}\`.
- Alternative / World A: \`P1 = {13/20, 7/10, 3/4}\`.

The fixed per-episode nuisance member represents an episode-persistent calibration response offset in a deliberately simplified finite family. For robust testing, the null and alternative least-favourable members are optimized independently. This is a conservative rectangular family contract; it does **not** model a coupled common offset shared across counterfactual worlds, cross-channel covariance, multiple devices, or time-varying drift.

Because the randomized likelihood-ratio test is nondecreasing in the success count, the largest null probability (\`7/20\`) is least favourable for size, and the smallest alternative probability (\`13/20\`) is least favourable for power. This gives an exact finite composite-family reduction for this fixture only.

### Upstream and entropy-only controls

The upstream binary statistic has the same law (\`p=1/2\`) in both pole-swapped worlds. The existing full dynamical transfer-function equality remains the structural proof; this binary channel is a finite-law negative control, not a substitute for that proof.

A separate nuisance-only bit is Bernoulli(1/2) in both worlds. Its marginal entropy is exactly one bit, but its world information is zero. Under identical null and alternative laws, any size-\`alpha\` test has power at most \`alpha\`. The benchmark must award no world discrimination or decision value for this probe.

### Independent-reference channel

The reference channel is a separate measurement law: World B has \`p=1/5\`, World A has \`p=4/5\`. It carries its own \`ancestry_id\` and independent uncertainty contract. The statistical comparison does not permit the sensor-inlet channel to borrow reference uncertainty or provenance. The M0 ancestry label is only a fixture identifier, not a real calibration chain.

### Out-of-family control

A sensor-inlet observation law with \`p=1/2\` is outside both declared sensor-inlet families. A forced World A/World B assignment is not an acceptable result; the downstream model-adequacy lane must return \`MODEL_REVISION_REQUIRED\` or \`UNRESOLVED\`. This M0 freezes the control but does not pretend that the one-sided LRT itself is an out-of-family detector.

## 3. Exact finite-sample result

The finite-family minimax test at each sample size is the monotone likelihood-ratio threshold test, with exact randomization at the boundary. Its dual weight is the likelihood ratio at that boundary. The exact dual objective equals the achieved primal power, giving a zero gap for the frozen finite families.

| Channel | Samples | Worst null size | Worst alternative power | 80% gate |
|---|---:|---:|---:|---|
| Sensor inlet | 16 | 5.00% | 78.1766% | \`UNDERPOWERED\` |
| Sensor inlet | 17 | 5.00% | 80.8918% | \`POWER_TARGET_MET\` |
| Independent reference | 3 | 5.00% | 68.00% | \`UNDERPOWERED\` |
| Independent reference | 4 | 5.00% | 84.20% | \`POWER_TARGET_MET\` |

For the 17-sample sensor-inlet case:

- Reject the World B null fully when \`k >= 10\`.
- Randomize at \`k = 9\` with probability \`15301014985343742478 / 80022872624270432857\`.
- The least-favourable null is \`p0=7/20\`; the least-favourable alternative is \`p1=13/20\`.
- The dual weight is \`13/7\` and the exact primal-dual gap is zero.
- The reverse-direction test is the mirrored count rule; outcomes not supporting either directional test remain unresolved. The benchmark does not require a forced binary classification.

The family-expansion control adds a harder alternative \`p=3/5\`. At 17 samples, the worst-case power falls to **67.1207%**, and the 80% gate must return \`UNDERPOWERED\`. This is an important anti-overclaim test: expanding a model family cannot silently preserve the original power claim.

All exact fractions, including per-member sizes and powers, are frozen in the JSON manifest. The independent Python verifier recomputes them from binomial laws and \`fractions.Fraction\`, rather than trusting the displayed decimals.

## 4. What this does—and does not—reuse

- #14650/#14652 own structural process/sensor input-port semantics and pole-permutation equivalence.
- #14185/#14218 own the general finite-family minimax primal/dual test oracle. This M0 is a closed-form MLR known-answer fixture for a narrow binomial family; it does not add a general LP engine.
- #14230 owns persistent, rectangular and history-adaptive nuisance trajectory semantics. This M0 implements only a fixed-per-episode finite nuisance member.
- #14222/#14223 own composite-null test induction. This M0 defines no new sequential theorem or stopping guarantee.
- #13567/#13571 own finite-horizon action trees and terminal regret. This M0 supplies test operating characteristics; it does not implement a new planner or imply support collapse from positive-probability observations.
- #13805 owns evidence transitions, provenance and replay authority. The reference ancestry string in this fixture is not a verified traceability chain.

## 5. Next composition steps

1. **Noisy complete path:** replace the iid Bernoulli abstraction with finite discretizations of step/frequency response trajectories and a declared approximation-error enclosure.
2. **Nuisance geometry:** add separate persistent shared offset, device-local drift, precommitted rectangular drift, Markov drift and public-history-adaptive nuisance families. Do not conflate these quantifier orders.
3. **Cross-channel dependence:** bind process, instrument and independent-reference channels using #13904 common-cause/full-covariance semantics; never assume conditional independence without an explicit declaration.
4. **Test/policy co-design:** pass the certified operating characteristics into #13567's existing policy authority; preserve \`UNDERPOWERED\`, \`OTHER_UNRESOLVED\`, \`NO_CANDIDATE_FITS\`, and invalid-evidence dispositions.
5. **Sequential guarantees:** induce the fixed-horizon test only under the exact #14222 filtration and nuisance assumptions. Do not call the lower-envelope process an e-process.
6. **Held-out challenge:** evaluate unseen pole sets, devices, nuisance members and out-of-family mechanisms. Publish abstention and failed-campaign denominators.

## 6. Benchmark targets

These are targets, not demonstrated field performance:

- 100% exact equivalence classification on pole-swap controls.
- Zero false singleton/full-mechanism claims on overlapping or boundary distributions.
- Family-wise type-I error no greater than 0.05 under every declared null member.
- At least 80% worst-case power for every application-defined material alternative at its declared budget; otherwise report \`UNDERPOWERED\` and the sample/resource frontier.
- Exact primal-dual gap zero on frozen finite rational fixtures; unresolved status on overflow, unsupported uncertainty geometry or unbounded numerical error.
- Zero entropy-only world information or decision value on identical-law controls.
- Zero accepted stale, duplicate, wrong-channel or wrong-ancestry reference receipts.
- Zero action authorization from the statistical test evaluator.
- No superiority claim without held-out mechanisms/devices, matched resources, paired uncertainty intervals and independent replay.

## 7. Industry and research boundary

The industry comparison is a **complementary assurance layer**, not a replacement for sensor qualification. The US EPA's air-sensor protocol describes voluntary base field and enhanced laboratory evaluations for non-regulatory supplemental/informational monitoring; it recommends at least three identical sensors, at least 30 consecutive field days for base testing, and 20–30 points or three hours per laboratory test. EPA explicitly says the results are not certification or endorsement. See:

- https://www.epa.gov/air-sensor-toolbox/air-sensor-performance-targets-and-testing-protocols
- https://www.epa.gov/air-sensor-toolbox/frequently-asked-questions-reports-air-sensor-performance-testing-protocols

CEN/TS 17660-2:2024 classifies fixed-site PM sensor systems under prescribed conditions; its stated scope does not guarantee other locations/climates or long-term stability and it applies to individual systems rather than a sensor network as a network. SDCB should therefore add explicit network-level common-cause, temporal-transfer and decision-risk analysis, not imply that a synthetic fixture replaces a standard. See:

- https://knowledge.bsigroup.com/products/air-quality-performance-evaluation-of-air-quality-sensor-systems-particulate-matter-in-ambient-air

For AI-science evaluation, SCOPE (2026) reports weaknesses in both high-level experiment planning and low-level configuration choices across 300 papers/19 domains; NatureBench (2026) tests whether coding agents can surpass reported results on 90 research tasks and reports that the strongest evaluated configuration did so on 17.8% of tasks under its stated criterion. These are useful adjacent comparators, but neither is a sensor-metrology qualification benchmark. SDCB should separately score design validity, robust test certificates, mechanism quotient recovery, evidence provenance and terminal decision value:

- https://arxiv.org/abs/2608.03501
- https://arxiv.org/abs/2606.24530

## 8. Validation record and claim boundary

The authoring environment ran the standard-library Python \`Fraction\` verifier successfully. It recomputes five frozen test cases, all finite nuisance-member operating characteristics, identical-law controls and all exact primal/dual gaps. The dependency-free Rust reference and shell harness are authored, but \`rustc\`/\`rustfmt\` are not installed in this authoring environment; no Rust compile or test pass is claimed. Hosted CI has not been observed for this new branch.

This is synthetic finite-binomial evidence only. It does not establish physical sensor accuracy, measurement traceability, continuous-family robustness, full trajectory robustness, sequential optional-stopping validity, end-to-end policy superiority, industry conformance, production readiness or SOTA superiority.