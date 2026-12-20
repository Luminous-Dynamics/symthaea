# SDCB noisy pole-swap M0 — finite-sample intervention evidence

**Status:** exact synthetic known-answer benchmark; Python `Fraction` verifier checks the six-point minimum-sample frontier and convex-mixture overlap; focused Rust 1.96 hosted reference workflow passed 6/6 tests on exact PR head `8a0ab54e276fe2eaac2f1fb34fd6d5ebe3931866` in run [#50659156046](https://github.com/Luminous-Dynamics/symthaea/actions/runs/50659156046).  
**Parent:** #13691 active scientific intelligence; #14260 noisy intervention-law composition.  
**Composes with:** #14002/#14003 process/instrument response; #14650/#14652 input-port and pole-permutation fixtures; #14185/#14218 finite-family robust testing; #14230 nuisance trajectory contracts; #14222/#14223 composite-null induction; #13567/#13571 policy-tree authority; #13805 evidence transition authority.  
**Machine fixture:** `docs/research/SDCB_NOISY_POLE_SWAP_M0_V1.json`  
**Independent exact verifier:** `scripts/research/validate_sdcb_noisy_pole_swap_m0.py`  
**Rust reference:** `scripts/research/sdcb_noisy_pole_swap_m0.rs`

## 1. Paradigm shift

The structural pole-swap fixture answers **whether** an intervention changes identifiability. This M0 asks **how much noisy evidence** the intervention produces at a finite sample budget, under an explicit nuisance-family contract.

The new object is an intervention-conditioned family of complete finite trajectory laws:

`(input port, sample budget, mechanism family, nuisance member) -> law of observed count and decision-test operating characteristics`.

The benchmark keeps these claims separate:

1. **Structural identifiability:** what the ideal input/output map can distinguish.
2. **Finite-sample evidence:** worst-case size and power under the declared noisy law.
3. **Decision sufficiency:** whether the evidence supports a terminal choice at the required loss/risk threshold.
4. **Evidence authority:** whether the reference/calibration provenance is valid and accepted.
5. **Physical authorization:** not provided by this statistical fixture.

A sensor-inlet experiment may separate two ideal mechanisms structurally and still be `UNDERPOWERED` at 16 observations. The benchmark must not turn an ideal response difference into a finite-sample certificate.

## 2. Frozen M0 observation model

This is deliberately a small exact abstraction, not a sensor-physics model. For one declared channel and one fixed nuisance member, observations are conditionally iid Bernoulli with parameter `p`; the count `k` is sufficient for the complete declared binary trajectory law. The nuisance member is fixed for the whole episode.

All probabilities are exact rational numbers. The one-sided test is

`H0: p in P0` versus `H1: p in P1`,

with `alpha = 1/20` and minimum material power target `4/5`.

### Sensor-inlet channel

The finite world-conditioned families are:

- Null / World B: `P0 = {1/4, 3/10, 7/20}`.
- Alternative / World A: `P1 = {13/20, 7/10, 3/4}`.

The fixed per-episode nuisance member represents an episode-persistent calibration response offset in a deliberately simplified finite family. For robust testing, the null and alternative least-favourable members are optimized independently. This is a conservative rectangular family contract; it does **not** model a coupled common offset shared across counterfactual worlds, cross-channel covariance, multiple devices, or time-varying drift.

Because the randomized likelihood-ratio test is nondecreasing in the success count, the largest null probability (`7/20`) is least favourable for size, and the smallest alternative probability (`13/20`) is least favourable for power. This gives an exact finite composite-family reduction for this fixture only.

### Upstream and entropy-only controls

The upstream binary statistic has the same law (`p=1/2`) in both pole-swapped worlds. The existing full dynamical transfer-function equality remains the structural proof; this binary channel is a finite-law negative control, not a substitute for that proof.

A separate nuisance-only bit is Bernoulli(1/2) in both worlds. Its marginal entropy is exactly one bit, but its world information is zero. Under identical null and alternative laws, any size-`alpha` test has power at most `alpha`. The benchmark must award no world discrimination or decision value for this probe.

### Independent-reference channel

The reference channel is a separate measurement law: World B has `p=1/5`, World A has `p=4/5`. It carries its own `ancestry_id` and independent uncertainty contract. The statistical comparison does not permit the sensor-inlet channel to borrow reference uncertainty or provenance. The M0 ancestry label is only a fixture identifier, not a real calibration chain.

### Out-of-family control

A sensor-inlet observation law with `p=1/2` is outside both declared sensor-inlet families. A forced World A/World B assignment is not an acceptable result; the downstream model-adequacy lane must return `MODEL_REVISION_REQUIRED` or `UNRESOLVED`. This M0 freezes the control but does not pretend that the one-sided LRT itself is an out-of-family detector.

## 3. Exact finite-sample result

The finite-family minimax test at each sample size is the monotone likelihood-ratio threshold test, with exact randomization at the boundary. Its dual weight is the likelihood ratio at that boundary. The exact dual objective equals the achieved primal power, giving a zero gap for the frozen finite families.

| Channel | Samples | Worst null size | Worst alternative power | 80% gate |
|---|---:|---:|---:|---|
| Sensor inlet | 16 | 5.00% | 78.1766% | `UNDERPOWERED` |
| Sensor inlet | 17 | 5.00% | 80.8918% | `POWER_TARGET_MET` |
| Independent reference | 3 | 5.00% | 68.00% | `UNDERPOWERED` |
| Independent reference | 4 | 5.00% | 84.20% | `POWER_TARGET_MET` |
| Convex-mixture overlap control | 1 | 5.00% | 5.00% upper bound | `UNRESOLVED_MIXTURE_OVERLAP` |

For the 17-sample sensor-inlet case:

- Reject the World B null fully when `k >= 10`.
- Randomize at `k = 9` with probability `15301014985343742478 / 80022872624270432857`.
- The least-favourable null is `p0=7/20`; the least-favourable alternative is `p1=13/20`.
- The dual weight is `13/7` and the exact primal-dual gap is zero.
- The reverse-direction test is the mirrored count rule; outcomes not supporting either directional test remain unresolved. The benchmark does not require a forced binary classification.


### Convex-hull overlap witness

The benchmark also includes a stronger negative control than pairwise identical laws. The null family has two individual Bernoulli laws, p=1/4 and p=3/4. The alternative is Bernoulli(p=1/2). Neither null member equals the alternative, but the equal mixture of the two null laws is exactly the alternative law:

\[\tfrac12\operatorname{Bern}(\tfrac14)+\tfrac12\operatorname{Bern}(\tfrac34)=\operatorname{Bern}(\tfrac12).\]

Therefore the alternative lies in the convex hull of the null family. For any randomized test \(\phi\) with size at most \(\alpha\) under both null members, its power under the alternative is at most the same equal-weight average of the two null sizes, hence at most \(\alpha=1/20\). The constant test \(\phi(x)=1/20\) attains that bound. The equal null mixture is an exact dual witness with weights (1/2, 1/2), dual objective 1/20 and zero primal-dual gap. The exact total-variation distance between the witness mixture and alternative is zero.

This fixture is the correct expected `UNRESOLVED_MIXTURE_OVERLAP` result even though no individual null member is identical to the alternative. It prevents an evaluator from declaring robust identification based only on pairwise comparisons or a finite set of singleton model labels.

The family-expansion control adds a harder alternative `p=3/5`. At 17 samples, the worst-case power falls to **67.1207%**, and the 80% gate must return `UNDERPOWERED`. This is an important anti-overclaim test: expanding a model family cannot silently preserve the original power claim.

### Minimum-sample / detectable-effect frontier

For a fixed least-favourable null (p_0=7/20), fixed size (α=0.05), and target worst-case power (0.80), the fixture freezes a minimum sample count for six alternative effect sizes. This is a simple-boundary frontier with one (p_1) per row; it is not the full composite trajectory/noise contract.

| Null (p_0) | Alternative (p_1) | Absolute gap | Minimum (n) | Power at (n) | Power at (n-1) |
|---:|---:|---:|---:|---:|---:|
| 0.35 | 0.55 | 0.20 | 38 | 80.38% | 79.35% |
| 0.35 | 0.60 | 0.25 | 24 | 80.17% | 78.00% |
| 0.35 | 0.625 | 0.275 | 20 | 80.97% | 78.16% |
| 0.35 | 0.65 | 0.30 | 17 | 80.89% | 78.18% |
| 0.35 | 0.70 | 0.35 | 13 | 83.93% | 78.93% |
| 0.35 | 0.75 | 0.40 | 9 | 81.45% | 74.20% |

The exact Python `Fraction` verifier recomputes each row and enumerates every smaller positive sample count to prove minimality, not merely (n) and (n-1). A separate JavaScript BigInt rational replay independently reproduced all six exact powers, prior-(n) powers, size (1/20), and zero primal-dual gaps. The Rust (u128) unit-test reference covers the small frozen M0 cases; the arbitrary-precision Python verifier owns the 38-sample frontier to avoid bounded-integer overflow. These rows turn an isolated power threshold into a measurable minimum-detectable-effect / sample-resource curve.

All exact fractions, including per-member sizes and powers, are frozen in the JSON manifest. The independent Python verifier recomputes them from binomial laws and `fractions.Fraction`, rather than trusting the displayed decimals.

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
4. **Test/policy co-design:** pass the certified operating characteristics into #13567's existing policy authority; preserve `UNDERPOWERED`, `OTHER_UNRESOLVED`, `NO_CANDIDATE_FITS`, and invalid-evidence dispositions.
5. **Sequential guarantees:** induce the fixed-horizon test only under the exact #14222 filtration and nuisance assumptions. Do not call the lower-envelope process an e-process.
6. **Held-out challenge:** evaluate unseen pole sets, devices, nuisance members and out-of-family mechanisms. Publish abstention and failed-campaign denominators.

## 6. Benchmark targets

These are preregisterable targets, not demonstrated field performance. Keep synthetic theorem checks and empirical deployment claims in separate scorecards.

### Exact / synthetic gates

- 100% exact equivalence classification on pole-swap and multi-pole permutation controls.
- Zero false singleton/full-mechanism claims on pairwise-identical, convex-mixture-overlap, boundary and no-sensor-coupling controls.
- Family-wise type-I error no greater than 0.05 under every declared null member and every supported nuisance transition law.
- At least 80% worst-case power for each application-defined material alternative at its declared resource budget; otherwise report `UNDERPOWERED` and the sample/reference/resource frontier.
- Exact primal-dual gap zero on frozen finite rational fixtures; unresolved status on overflow, unsupported uncertainty geometry, incomplete family definition or unbounded numerical error.
- 100% exact minimum-sample frontier reproduction: every frozen frontier row must meet the target at its declared (n), and every smaller positive (n) must remain below target.
- Zero entropy-only world information or decision value on identical-law controls.
- Zero accepted stale, duplicate, wrong-channel or wrong-ancestry reference receipts.
- Zero action authorization from the statistical test evaluator.

### Empirical / transfer gates

- For nominal 95% measurement or prediction intervals, 93–97% empirical coverage **within each preregistered held-out device × site × season × concentration stratum**, not only pooled. Publish interval width and the denominator; underpowered strata remain unresolved.
- At least 95% selective mechanism/decision accuracy at at least 80% claim coverage on labelled held-out campaigns. Publish the full risk–coverage curve, out-of-family recall and every abstention reason.
- No more than 5% normalized terminal decision regret against the strongest admissible reference on held-out campaigns; retain a stricter 2% gate against the exact #13567 oracle on tiny finite cases.
- Target at least 10% lower terminal decision loss per matched total resource cost than the strongest preregistered admissible baseline, with paired uncertainty intervals excluding zero. This is an ambition, not a current result.
- At matched terminal loss and coverage, target at least 10% fewer reference measurements or collocation-days than a fixed/adaptive conventional baseline. Do not count simulated or untraceable references as physical savings.
- Zero false `GUARANTEED`-style claims outside the measured/calibrated validity envelope; zero silent fallback to pooled or in-domain performance when a held-out stratum is unsupported.

### Comparative integrity

- No superiority claim without held-out mechanisms, devices, sites, seasons and nuisance families; identical measurement definitions, resource vectors, deadlines and safety constraints; paired uncertainty intervals; independent replay; and complete failure/abstention denominators.
- Report cost in separate dimensions (sensor samples, reference operations, calibration time, compute, energy and elapsed time). A single scalar cost is allowed only when its exchange rates are justified and preregistered.

## 7. Industry and research boundary

The industry comparison is a **complementary assurance layer**, not a replacement for sensor qualification. The US EPA's air-sensor protocol describes voluntary base field and enhanced laboratory evaluations for non-regulatory supplemental/informational monitoring; it recommends at least three identical sensors, at least 30 consecutive field days for base testing, and 20–30 points or three hours per laboratory test. EPA explicitly says the results are not certification or endorsement. See:

- https://www.epa.gov/air-sensor-toolbox/air-sensor-performance-targets-and-testing-protocols
- https://www.epa.gov/air-sensor-toolbox/frequently-asked-questions-reports-air-sensor-performance-testing-protocols

CEN/TS 17660-2:2024 classifies fixed-site PM sensor systems under prescribed conditions; its stated scope does not guarantee other locations/climates or long-term stability and it applies to individual systems rather than a sensor network as a network. SDCB should therefore add explicit network-level common-cause, temporal-transfer and decision-risk analysis, not imply that a synthetic fixture replaces a standard. See:

- https://knowledge.bsigroup.com/products/air-quality-performance-evaluation-of-air-quality-sensor-systems-particulate-matter-in-ambient-air

**Metrological traceability is a property of the measurement result, not merely a calibrated instrument or calibration report.** NIST defines it as relation to a reference through a documented unbroken chain of calibrations, each contributing to measurement uncertainty. A future SDCB reference channel must therefore bind the measurand, measurement system, value and uncertainty, each calibration/reference link, and the assurance status applicable at the time of the measurement. The M0 string `reference-chain-m0-independent-v1` is only a synthetic identifier and must never be treated as a traceability receipt. See:

- https://www.nist.gov/metrology/metrological-traceability
- https://csrc.nist.gov/glossary/term/traceability_metrological

### Current scientific-agent benchmark landscape

SDCB should benchmark against adjacent systems without collapsing their different questions into one score:

- **SCOPE** evaluates whether an agent can specify complete experiments and choose suitable datasets, baselines and metrics. Its 300-paper / 19-domain study finds persistent low-level configuration bottlenecks and introduces OptED's staged, tool-assisted, rule-constrained workflow. SDCB should borrow the *separation of planning stages and hard configuration constraints*, but score the actual measurement law, uncertainty contract and operating characteristics rather than a judge-only plan rubric. https://arxiv.org/abs/2608.03501
- **Causal-Discovery-Bench** is the closest sequential-design comparator: 3,802 episodes, 13 models from five vendors and 40 metrics across seven families. Its October 2026 paper attributes 94.5% of scored mistakes to inadequate experiment design / premature conclusions rather than inference on curated data. SDCB should reproduce its resource-aware sequential-design challenge where appropriate, then add metrology-specific truth: role/port ambiguity, complete trajectory nuisance laws, size/power certificates, calibration ancestry, out-of-family refusal and decision loss. Do not claim novelty for sequential causal experimentation itself. https://arxiv.org/abs/2611.09934
- **FIRE-Bench** evaluates full-cycle rediscovery of documented findings from research questions, requiring experiment design, execution and evidence-backed conclusions. Its ICML 2026 study reports that even strong agents remain below 50 F1 with substantial run-to-run variation. SDCB can contribute a narrower high-assurance testbed where exact known answers, certificates and invalid-evidence controls make every claim machine-checkable. https://proceedings.mlr.press/v306/wang26d.html
- **NatureBench** tests coding-agent ability to match or surpass published Nature-family scientific ML results across 90 containerized tasks and six domains. The current public page presents different snapshots depending on the selected setup: one main view reports 33.3% best Surpass-SOTA, 61.1% best Match-SOTA and 91.1% top completion, while the explicit all-setups view reports 26.7%, 62.2% and 97.8%, respectively. Those are different evaluation configurations / page views, not a single directly comparable score. Quote the view and setup with every result. SDCB should adopt per-task hidden holdouts, resource normalization, completion / invalid-run reporting and independent reproduction—not compare its statistical assurance metrics directly to NatureBench's SOTA-relative ML metric. https://frontisai.github.io/NatureBench/ and https://frontisai.github.io/NatureBench/?setup=all and https://arxiv.org/abs/2606.24530

**Positioning:** those benchmarks address experiment-plan quality, general causal exploration, scientific rediscovery and task-specific model performance. SDCB's proposed differentiator is an evidence-first *measurement and decision assurance layer*: identifiable quotient recovery; intervention-port correctness; worst-case finite-sample size/power; explicit nuisance quantifier order; continuous-family error enclosures; traceable cross-channel covariance; abstention under overlap / model inadequacy; and terminal decision regret. This is a composition claim to be tested, not a claim that SDCB already outperforms those benchmarks.

### Competitive evaluation protocol

Use a shared frozen challenge manifest and report separate scorecards rather than one aggregate:
1. **Design:** feasibility, intervention validity, safe input constraints, sample/reference allocation and resource Pareto frontier.
2. **Statistics:** per-member type-I error, worst-case power, primal/dual gap, coverage, overlap witnesses and minimum-detectable-effect frontier.
3. **Mechanism:** orbit recall, false orbit split, correct quotient cardinality, false singleton/full-mechanism rate, and held-out symmetry generalization.
4. **Evidence:** stale / wrong-channel / duplicate / wrong-ancestry rejection, complete receipt replay, uncertainty propagation, and zero mutation on invalid evidence.
5. **Decision:** terminal loss/regret, decision-invariant no-acquisition rate, cost per justified decision, correct `UNDERPOWERED` / `OTHER_UNRESOLVED` / `MODEL_REVISION_REQUIRED` abstention.
6. **Agent robustness:** completion rate, invalid-run denominator, variance across seeds, budget overruns, and performance after removing web access or model priors.

Baselines must share the same input/output data, hidden seeds, episode budget, compute limit, action space, deadline, uncertainty family and scoring script. Include fixed/passive sampling, FIM/CRLB and D/E-optimal design, profile-likelihood practical identifiability, robust OMSE, safe multisine, EIG with a separately declared prior, greedy robust-power / decision-loss gain, the exact finite-family oracle, known-symmetry quotient oracle, and the existing #13567 policy oracle. A claimed improvement must exceed baseline uncertainty on held-out mechanisms, devices and nuisance families; include failed and abstained episodes in denominators.

SDCB should aim first for **correctness dominance**, not a vanity leaderboard lead: zero false uniqueness on equivalence controls; family-wise alpha controlled for every declared null; no power claim over 80% unless certified at that exact budget; exact zero-gap finite oracle cases; zero unsupported continuous-family claims; zero invalid-evidence admission; and at most 2% regret against the exact small-case policy oracle. Only after these gates hold should the programme target at least 10% lower terminal decision loss per matched resource cost than the strongest preregistered admissible baseline, with a paired confidence interval excluding zero.

## 8. Validation record and claim boundary

The authoring environment ran the standard-library Python `Fraction` verifier successfully. It recomputes five frozen binomial test cases, every finite nuisance-member operating characteristic, identical-law controls, the convex-mixture overlap witness (including exact TV=0 and its primal/dual certificate), and all six minimum-sample frontier rows, enumerating every smaller positive sample count for each row. A separate JavaScript BigInt rational replay independently reproduced the frontier fractions. The focused hosted workflow [#50659156046](https://github.com/Luminous-Dynamics/symthaea/actions/runs/50659156046) passed on exact PR head `8a0ab54e276fe2eaac2f1fb34fd6d5ebe3931866`: Python verifier, Rust 1.96 formatting, warnings-denied compilation, and all six Rust tests. The general repository CI, governance and workflow-syntax jobs were skipped; this is not a full repository CI pass.

This is synthetic finite-binomial evidence only. It does not establish physical sensor accuracy, measurement traceability, continuous-family robustness, full trajectory robustness, sequential optional-stopping validity, end-to-end policy superiority, industry conformance, production readiness or SOTA superiority.