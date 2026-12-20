# MEL-HEAR-007 — Work × performer × annotator inference simulation v0

**Status:** research-only synthetic calibration; no production estimator selected  
**Date:** 20 December 2026  
**Parent owner:** [#14030 — independent musician annotations](https://github.com/Luminous-Dynamics/symthaea/issues/14030)  
**Composes:** [#14019 paired inference](https://github.com/Luminous-Dynamics/symthaea/pull/14019), [#14026 crossed work/performer inference](https://github.com/Luminous-Dynamics/symthaea/issues/14026), [#14030 annotation receipts and panel protocol](https://github.com/Luminous-Dynamics/symthaea/issues/14030), and the existing [MEL-GROUND-007 reliability profile](MEL-GROUND-007-CORPUS-ANNOTATION-RELIABILITY-V1.md).

## 1. Why this is a separate sampling axis

The work/performer design and the annotation design are not the same experiment.

- A source work can contain multiple performers.
- A performer can appear in multiple works.
- A musician-annotator can rate many work/performer items.
- Multiple annotators can rate the same item, with real disagreement.

The same annotator's ratings are therefore dependent across items. A work × performer bootstrap that treats the observed rater panel as fixed cannot represent uncertainty from sampling new annotators. An item-wise bootstrap is even less defensible: it turns repeated ratings into fictitious independent samples.

This slice does **not** extend the #14026 intake classifier or clone the nominal-alpha scorer. It asks whether the uncertainty calculation for a paired model comparison changes when the independent annotator sampling axis is represented explicitly.

## 2. Estimand: agreement with a sampled practitioner, not universal truth

For a fixed item i, annotator a, baseline model M0, candidate model M1, and that annotator's retained disposition Yia, define:

    Dia = 1[M1(i) = Yia] - 1[M0(i) = Yia] ∈ {-1, 0, +1}.

The target in this simulation is the expected paired change in annotation-relative concordance over newly sampled works, performers and qualified annotators.

This is deliberately narrower than "musical correctness." An annotator's judgment is a practitioner observation, not an infallible gold label. The result must not silently turn panel agreement into latent musical truth.

Ambiguous and NotEstimable remain first-class dispositions in the real protocol. A production scoring contract must predeclare whether these states contribute to coverage, a separate decision-quality endpoint, or a justified set-valued score. This v0 Gaussian simulation isolates sampling dependence and does not yet generate the full four-state annotation process.

## 3. Synthetic data-generating process

Each complete panel has:

- 24 source-work clusters;
- 12 performer clusters crossed with works;
- 4, 8 or 16 annotator clusters crossed with the work × performer cells;
- one paired concordance-difference outcome per work × performer × annotator cell.

The latent paired advantage is:

    Z_wpa = μ + u_w + v_p + r_a + ε_wpa,

where independent normal effects represent work, performer, annotator and residual variation. The observed paired difference is +1 above a positive threshold, -1 below its negative, and 0 between them. The population expectation is known analytically from the normal distribution, so interval coverage can be assessed without treating generated observations as their own truth.

Two regimes are retained:

- **Null:** μ=0, whose population expected difference is exactly zero.
- **Positive shift:** μ=0.12, whose population expected paired difference is approximately 0.06698371 under the frozen variance and threshold parameters.

The fixed seed is 20261220. Each condition uses 400 Monte Carlo panels and 199 bootstrap draws. The full machine-readable report is research/mel-hear-007/annotator-axis-simulation-v0.json.

## 4. Methods compared

1. **iid_normal_naive:** ordinary individual-rating standard error; intentionally ignores crossed dependence.
2. **work_only_percentile:** resamples work clusters, leaving performers and annotators fixed.
3. **work_performer_percentile:** two-way pigeonhole bootstrap over works and performers, leaving annotators fixed.
4. **work_performer_annotator_percentile:** three-way pigeonhole bootstrap; independently resamples all three cluster dimensions and multiplies their cell multiplicities.
5. **work_performer_annotator_t_reference:** research-only symmetric interval using the three-way bootstrap standard deviation and a Student-t critical value with degrees of freedom min(G_work, G_performer, G_annotator) - 1.

The final method is a small-sample diagnostic, **not** CR2, a general multiway cluster-robust variance estimator, a wild-cluster bootstrap, or a production recommendation. Its near-nominal behavior in this one DGP is a hypothesis to stress-test, not proof of validity.

## 5. Results

### Null calibration — nominal 95% interval coverage

| Annotators | IID naive | Work only | Work × performer | Three-way percentile | Three-way t-reference |
|---:|---:|---:|---:|---:|---:|
| 4 | 12.75% | 32.00% | 60.00% | 86.00% | 97.50% |
| 8 | 15.25% | 43.50% | 72.00% | 91.00% | 95.25% |
| 16 | 15.00% | 46.75% | 76.25% | 92.25% | 96.00% |

Under the null, interval exclusion is the implied two-sided false-positive rate. The naive and work-only approaches are severely anti-conservative in this DGP. The two-way work × performer bootstrap also misses annotator-induced dependence. Adding the annotator axis improves coverage, but the plain percentile interval still undercovers, especially with fewer sampled annotators.

### Positive-shift calibration — nominal 95% interval coverage

| Annotators | IID naive | Work only | Work × performer | Three-way percentile | Three-way t-reference |
|---:|---:|---:|---:|---:|---:|
| 4 | 18.25% | 34.25% | 61.00% | 89.50% | 96.25% |
| 8 | 13.25% | 36.25% | 70.00% | 90.50% | 94.75% |
| 16 | 10.75% | 44.75% | 79.75% | 92.25% | 94.25% |

Coverage Monte Carlo standard errors are included per method in the JSON evidence. The t-reference intervals are substantially wider than the percentile intervals. At four annotators, mean interval width is about 1.34 on a response scale bounded by -1 and +1. That is a meaningful warning about precision: conservative coverage is not useful if the interval becomes too wide to support a decision.

### Interpretation

The decisive result is not that the t-reference method "wins." It is that omitting a genuine dependence axis can make nominal confidence intervals grossly overconfident. The three-way percentile result is also not automatically adequate. A plausible fix must be compared across data-generating processes, including cases where it becomes too conservative or loses power.

## 6. What this does and does not qualify

It demonstrates, for one balanced Gaussian random-effects DGP, that annotator sampling can materially change uncertainty in paired concordance comparisons.

It does **not** qualify:

- real-world musician recruitment or identity deduplication;
- non-random annotator assignment, expertise effects or annotator-by-property interactions;
- missing, unbalanced or disconnected work/performer incidence;
- nested tasks, repeated ratings within cells, sessions or multi-performer ensemble membership;
- informative missingness, heavy tails, influential raters or crossed random slopes;
- the reliability or validity of any musical label;
- model accuracy, model superiority, or population generalization.

The t-reference interval is not promoted to production. It is one candidate in the next simulation matrix.

## 7. Paradigm shift: separate the three uncertainty layers

The evaluation contract should expose three distinct quantities instead of collapsing them into one confidence interval:

1. **Reference-panel uncertainty:** how much the measured relation changes across qualified annotators and their disagreement.
2. **Performance-population uncertainty:** how much it changes across new works, performers, sessions and ensembles.
3. **Model-execution uncertainty:** how much it changes across model/runtime nondeterminism, decoding and repeated execution where those are part of the deployment estimand.

These layers require different evidence and may require separate intervals or a joint model. Nominal Krippendorff alpha remains a descriptive reliability statistic for categorical dispositions; it is not a substitute for a model-comparison interval, a label-validity test, or unitizing alpha-U.

A stronger study should also use **rater-disjoint validation**: one cohort can help refine the rubric and pilot workflow, while a separately recruited, blinded evaluation cohort is held out from model/prompt development. This prevents a system from being optimized against the same people who later certify its performance. The held-out annotators are still sampled clusters; disjointness prevents leakage, not dependence.

## 8. Next qualification matrix

Before choosing an estimator, extend the known-answer oracle to:

- annotator counts 3, 4, 5, 8, 12, 16, 24 and 32;
- work and performer support sweeps, including one small axis at a time;
- unequal annotator workloads and incomplete rater × item assignment;
- MCAR and explicitly informative missingness;
- heavy-tailed rater severity and annotator × property random slopes;
- adversarial high-leverage works, performers and annotators;
- rubric drift, rater learning, order effects and repeated-item memory;
- four-state Same / Different / Ambiguous / NotEstimable responses;
- disjoint validation raters and crossed raters within the same evaluation cohort.

Compare at least a properly implemented multiway wild-cluster bootstrap, an appropriately specified small-sample multiway cluster-robust correction, delete-cluster/jackknife methods, and the current pigeonhole candidates. Each needs independent known-answer coverage and type-I error checks under the exact same estimand. Do not rename a simple t multiplier as CR2 or wild bootstrap.

## 9. Prospective acceptance targets

These are targets for future qualification, not claims about this v0 result:

- At least 1,000 Monte Carlo replications per principal scenario, with Monte Carlo uncertainty reported.
- Nominal 95% interval coverage in a predeclared 92–98% band across supported scenarios.
- Null two-sided false-positive rate no greater than 7% in each supported scenario.
- Report power, interval width, bias, coverage and the rejection rate for unsupported designs together.
- 100% deterministic rejection of duplicated annotator IDs, duplicate rating records, changed policy/question/audio/order bindings and known leakage controls.
- 100% retention of original independent ratings and disagreement; no hidden majority-vote overwrite.
- 100% preservation of Ambiguous and NotEstimable as explicit states; no silent coercion to Same or Different.
- No annotator overlap between development and confirmatory validation cohorts when the study claims rater-disjoint evaluation.
- No universal minimum-rater rule: supported sample sizes must emerge from property-specific power and coverage qualification.

## 10. Integration boundaries

- #14030 owns the musician-governed annotation protocol, independent records, receipt binding and purpose-scoped permissions.
- Existing MEL-GROUND-007 owns nominal disposition reliability and temporal agreement; reuse it rather than duplicating its scorer.
- #14019 owns paired model comparison and existing source-work strata.
- #14026 owns work × performer × session/ensemble inference qualification.
- #14114 owns unbalanced work/performer estimands and incidence support.
- #10417 owns external benchmark, rights, split and protocol provenance.

This simulation is a research dependency for #14030, not a replacement for any of those owners.

## 11. External benchmark context

This work should eventually qualify against held-out real-performance panels and external systems, not synthetic scores alone:

- [MusicListenBench](https://arxiv.org/abs/2611.29375) separates FLIP changes from STAY acoustic nuisance changes. Its paper reports a 74.2% result for Gemini 2.5 Pro versus 87.0% human listeners on its rendered FLIP/STAY test; a post-trained Qwen2.5-Omni result reaches 86.0% while retaining a 25.7% false-flip rate. This is an unusually relevant precedent for measuring whether a model notices musically relevant changes without overreacting to sound-only changes.
- [PianoBench](https://arxiv.org/abs/2611.03839) reports at most 52.8% for open-weight audio-language models, compared with up to 93.2% when frontier models receive musical transcripts as text. This motivates matched audio, oracle-symbolic and no-audio controls rather than interpreting one raw score as understanding.
- [TAG-Bench](https://arxiv.org/abs/2609.01542) reports 31.2 mIoU, 21.5% recall at IoU ≥ 0.7 and at most 13.2% exact count accuracy for repeated occurrences among the evaluated systems. It motivates all-occurrence and temporal-evidence evaluation as separate outputs.
- [MUSE](https://ieeexplore.ieee.org/abstract/document/11462479) uses 10 perception/relational tasks and a 200-person human comparison, emphasizing the need for expert human reference and property-specific task design.
- [MUB](https://arxiv.org/abs/2610.22989) is an identity-masked resource under validation; its authors report unresolved annotation-agreement and recording-rights questions. It is not yet a completed contemporary-model leaderboard.

The benchmark strategy should be a matched panel with exact audio windows, independently authored property questions, FLIP/STAY counterfactuals, identity masking, oracle-symbolic diagnostic arms, audio-only arms, no-evidence controls, rater-disjoint evaluation and work/performer/annotator-aware inference. A model must not be able to win by memorizing labels, metadata or one rater's preferences.

## 12. Reproduction

~~~bash
python3 -m pip install -r research/mel-hear-007/requirements.txt
python3 research/mel-hear-007/simulate_annotator_axis.py --output /tmp/annotator-axis-simulation-v0.json
cmp /tmp/annotator-axis-simulation-v0.json research/mel-hear-007/annotator-axis-simulation-v0.json
python3 -m unittest discover -s research/mel-hear-007 -p 'test_*.py' -v
~~~

Python 3.13.5 and NumPy 2.3.5 are pinned in the focused workflow. Exact replay checks the retained synthetic artifact; it does not qualify the method for a real human study.
