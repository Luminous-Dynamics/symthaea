# MEL-HEAR-005 — Crossed performer × source-work inference simulation v0

**Status:** research-only simulation result; candidate method, not qualified inference  
**Date:** 27 November 2026  
**Owner:** issue #14026  
**Composes:** #13947 musical identity reducer and #14019 paired comparison layer  
**Annotation dependency:** #14030

## Executive result

The source-work-only interval in #14019 is appropriate only when source-work clusters are defensibly independent. In a controlled crossed random-effects simulation where the same performers contribute to multiple works, work-only resampling substantially undercovers a nominal 95% interval. A two-way pigeonhole bootstrap is promising in the balanced 30-work × 20-performer design, but still undercovers when the performer axis is small (30 works × 8 performers).

This is a design warning and a candidate-method result, not a production implementation or evidence about real musician cohorts.

## Why this matters

For a paired model comparison, define the cell-level candidate-minus-baseline effect as:

    d[w,p] = delta + u[w] + v[p] + e[w,p]

where source-work effects u and performer effects v are crossed, and e is a work-performer residual. In a complete balanced W × P design, the grand-mean variance is:

    Var(mean(d)) = tau_work^2 / W + tau_performer^2 / P
                   + sigma_cell^2 / (W * P)

When the same performers recur across works, a work-only bootstrap resamples work means but does not resample the shared performer axis. Its uncertainty can therefore be much too small. This is precisely the dependence condition that #14019 already excludes from its v1 claim.

## Simulation protocol

The research-only oracle is in research/mel-hear-005/simulate_crossed_bootstrap.py. It was executed with Python 3.13.5 and NumPy 2.3.5. The retained machine-readable output is simulation-v0.json; the NumPy version is part of the evidence identity.

- 1,000 independent Monte Carlo datasets per scenario.
- Nominal 95% percentile intervals.
- 399 bootstrap replicates for the work-disjoint control; 499 for each crossed scenario.
- Work-only bootstrap resamples W source-work clusters.
- Two-way pigeonhole bootstrap independently resamples W works and P performers; each observed cell receives the product of its work and performer multiplicities.
- The same paired cell effect is used throughout; this is a paired contrast, not an independent-arm comparison.
- Fixed seeds are committed in the script. Coverage Monte Carlo standard errors are reported.

### Results

| Design | Work-only coverage | Two-way coverage | Mean interval width: work-only | Mean interval width: two-way |
|---|---:|---:|---:|---:|
| 30 work-disjoint performer/work clusters; 4 within-work repeats | 93.8% | — | 0.2261 | — |
| 30 works × 20 recurring performers | 69.5% (MCSE 1.46 pp) | 93.7% (MCSE 0.77 pp) | 0.1332 | 0.2378 |
| 30 works × 8 recurring performers | 47.3% (MCSE 1.58 pp) | 90.8% (MCSE 0.91 pp) | 0.1444 | 0.4139 |

The crossed 30 × 20 estimator's empirical standard deviation was 0.0623 versus theoretical 0.0604. In the 30 × 8 case it was 0.1142 versus theoretical 0.1127. The candidate two-way method's interval coverage is close to nominal for the larger performer axis but materially low for only eight performers.

The disjoint control is consistent with retaining #14019's one-way work bootstrap when performers are nested within independently sampled work clusters. The crossed controls show why the same method must not be used when performers recur across works.

## Interpretation and limitations

1. **Do not generalize the 30 × 20 result into a universal method claim.** The design is balanced and complete, each cell has one performer identity, outcomes follow a Gaussian random-effects oracle, and there is no missingness, ensemble membership, or high-leverage cluster.
2. **Small performer axes remain a failure mode.** At eight performers, the pigeonhole percentile interval's 90.8% empirical coverage is not acceptable evidence for a nominal 95% interval. More clusters or a separately validated finite-sample method are required.
3. **Multi-performer cells are not solved.** Do not duplicate an ensemble trial once per member and count those copies as independent. The membership-set estimand and weighting must be explicit; otherwise classify the panel as descriptive-only.
4. **Nested sessions are not crossed performers.** Preserve work → performer/session hierarchy where appropriate; collapse repeated recordings only under a preregistered aggregation rule or model the nested random effect explicitly.
5. **Simulation is not authentication.** It says nothing about whether performer pseudonyms represent distinct people, whether audio labels are true, whether a cohort is representative, or whether rights/consent are valid.
6. **Percentile bootstrap is only one candidate.** CR2/small-sample corrections and multiway wild cluster bootstrap should be compared using frozen known-answer designs. Do not choose whichever method yields the narrowest interval.

## Candidate fail-closed design classifier

- **Work-disjoint independent clusters:** keep #14019's source-work bootstrap, only when the sampling manifest supports performer/session independence across works.
- **Crossed work × performer:** require stable performer commitments and an explicit work/performer incidence matrix; compare two-way pigeonhole bootstrap with multiway wild/CR2 alternatives. Retain both axes and their cluster counts in every report.
- **Nested sessions:** use an explicit hierarchy-aware profile; session IDs alone do not establish independent clusters.
- **Ensemble / multiple performers per trial:** use an explicit ensemble/team or set-membership design and estimand. Until qualified, emit descriptive estimates only.
- **Unknown or inconsistent identity links:** descriptive-only; no population interval.
- **Small axis:** suppress confirmatory intervals or mark exploratory until preregistered simulation demonstrates acceptable coverage and power for that axis size.

There is no automatic fallback to item-wise or source-work-only bootstrap when a crossed design is declared.

## Proposed qualification gates (not yet measured)

Before this candidate enters a production inference profile:

- Run at least 2,000 Monte Carlo datasets per preregistered DGP and enough bootstrap replicates to make Monte Carlo error negligible relative to the coverage tolerance.
- For nominal 95% intervals, target 93–97% empirical coverage in every supported design, with coverage Monte Carlo uncertainty reported.
- Null type-I error, bias, interval width, and paired-effect recovery must be reported by design, not pooled.
- Identity-linkage, incidence-matrix, row-order, item-order, and paired-equality negative controls must reject or remain exactly invariant as specified.
- No interval may be emitted for missing/ambiguous cluster axes, unresolved multi-performer cells, or a cluster count below the method-specific preregistered support floor.
- Independently reproduce at least one small design against an analytical or separately implemented oracle.

These are proposed gates, not achieved results. The 30-work floor in #14019 must not be reused as a performer-axis power calculation.

## Next implementation sequence

1. Freeze a versioned sampling-design manifest and design-classification report under #14026.
2. Add balanced crossed reference vectors and an independently implemented oracle; then implement a separately versioned Rust profile.
3. Compare one-way work bootstrap, performer bootstrap, two-way pigeonhole, CR2, and multiway wild bootstrap across balanced, unbalanced, sparse, nested, and small-axis designs.
4. Add property/factor strata only after design support is adequate for each stratum.
5. Join independently annotated audio evidence through #14030 / #14005; do not treat digest shape as authentication.
6. Keep #14019's historical v1 reports unchanged.

## Reproduction

Install the pinned research dependency from the repository root, then run:

    python -m pip install -r research/mel-hear-005/requirements.txt

Then execute:

    python research/mel-hear-005/simulate_crossed_bootstrap.py

The committed JSON output should be byte-identical with the pinned Python/NumPy pair. This Python utility is an offline research oracle only; no production Melothaea code or runtime path depends on it.


## Performer-axis support sweep — supplementary result

A second deterministic 1,000-dataset sweep varies the number of recurring performers while holding the number of works at 30 and the random-effect standard deviations at 0.18 (work), 0.30 (performer), and 0.30 (work×performer). It uses 399 bootstrap replicates per data set.

| Recurring performers | Work-only coverage | Two-way pigeonhole coverage |
|---:|---:|---:|
| 5 | 46.6% | 89.0% |
| 8 | 46.8% | 88.6% |
| 10 | 51.6% | 91.6% |
| 12 | 55.2% | 91.8% |
| 15 | 55.4% | 93.7% |
| 20 | 59.1% | 93.6% |
| 30 | 67.2% | 94.7% |
| 50 | 73.4% | 93.8% |

This sweep shows that the source-work-only interval remains badly under-covering even as the performer count grows, because the shared performer axis is omitted from the resampling. The two-way interval approaches the nominal 95% target as the performer axis grows, but is materially low at 5–12 performers in this DGP. This is a warning against setting a universal minimum cluster count from work count alone.

For this simulated variance structure, 15 or more performers is a useful region to investigate, not a validated universal cutoff: the 15/20/30/50 results are near 95%, but each has nontrivial Monte Carlo uncertainty and only one balanced Gaussian DGP. Other variance ratios, imbalance, leverage and missingness can change the support requirements.

The supplementary source and retained output are simulate_performer_axis_sweep.py and performer-axis-sweep-v0.json. Reproduction uses the pinned Python 3.13.5 / NumPy 2.3.5 environment.


## Unbalanced, small-axis and finite-sample stress suite — supplementary v0

This supplement compares three intervals for an intercept-only paired-effect estimand: (1) the existing one-way source-work pairs bootstrap; (2) row/column pigeonhole bootstrap with product multiplicities and a realized observed-cell denominator; and (3) a research-only two-way cluster-sandwich inclusion-exclusion diagnostic with finite cluster factors and a Student-t reference using the smaller-axis degrees of freedom.

### Results

All rows use 1,000 simulated datasets and 399 bootstrap replicates. Nominal coverage is 95%; Monte Carlo standard errors are retained in the machine-readable output.

| Design | Work-only | Two-way pigeonhole | Two-way sandwich diagnostic |
|---|---:|---:|---:|
| 30 works × 5 performers | 40.3% | 86.6% | 94.3% |
| 30 works × 8 performers | 48.1% | 91.2% | 95.6% |
| 30 × 20, 30% MCAR cells missing | 62.6% | 92.6% | 93.8% |
| 30 × 20, heterogeneous edge incidence | 66.9% | 95.3% | 95.4% |
| 30 × 20, heavy-tailed t(3) work/performer effects | 59.1% | 93.0% | 95.8% |
| 30 × 20, balanced zero-sum high-leverage clusters | 81.7% | 99.9% | 99.9% |
| 30 × 20, nested heteroskedastic session noise + 30% MCAR | 65.9% | 95.6% | 95.3% |

The one-way work bootstrap severely undercovers whenever the shared performer axis matters. The two-way pigeonhole interval is close to nominal in the larger-axis incomplete and nested-session designs but materially low with five and eight performers. The sandwich diagnostic reaches 94–96% in these Gaussian small-axis and incomplete-panel scenarios, but its intervals are substantially wider for the five-performer panel (mean width 0.728 versus 0.481 for pigeonhole and 0.154 for work-only). The balanced high-leverage stress case produces 99.9% coverage for both two-way methods; this indicates conservatism for that DGP, not superiority.

### Mathematical boundary

The sandwich diagnostic is specialized to the mean of paired cell differences. Let the observed-cell residual be e[w,p] = d[w,p] − mean(d). Define work and performer score sums S[w] = Σp e[w,p] and T[p] = Σw e[w,p]. The implemented finite-sample variance diagnostic is:

    V = ( W/(W−1) Σw S[w]^2
        + P/(P−1) Σp T[p]^2
        − N/(N−1) Σobserved e[w,p]^2 ) / N^2

where N is the number of observed work-performer cells. A two-sided Student-t interval uses df = min(W−1, P−1). This is an intercept-only CGM-style inclusion-exclusion diagnostic; it is not a general CRVE implementation and is not CR2. It is not a wild-cluster bootstrap. The frozen t critical values are limited to the tested design degrees of freedom (4, 7 and 19).

### Interpretation and next method-selection step

- The two-way resampling denominator must be the sum of product multiplicities over observed cells. Dividing by W×P is only valid for a complete balanced panel.
- Pigeonhole and sandwich results are candidate evidence for the simulated estimand, not a universal ranking. The five-performer sandwich interval is much wider, and the high-leverage scenario is highly conservative.
- The simulated missingness mechanisms are outcome-independent. Informative missingness, nonignorable recruitment, and identity-dependent selection require explicit design weights or descriptive-only disposition.
- The nested-session DGP is collapsed to cell means with heteroskedastic session contributions. It does not qualify direct session-level resampling or arbitrary session/work/performer multiway dependence.
- Ensemble trials remain set-valued observations. They must not be duplicated once per performer and treated as independent cells. Until an ensemble estimand is preregistered, classify them as descriptive-only.
- The next inferential research comparison is a design-appropriate multiway wild-cluster bootstrap and CR2/CR3-style small-sample methods, checked against an independently implemented oracle. Do not simply add a lint-suppressed or loosely named implementation.

The exact research source is research/mel-hear-005/simulate_unbalanced_small_axis.py; retained output is research/mel-hear-005/unbalanced-small-axis-v0.json. Local version: Python 3.13.5 / NumPy 2.3.5. Exact repository replay is a separate workflow check.


## Fail-closed sampling-design classifier — research tooling v1

Added a dependency-free structural classifier and standard-library tests:

- classify a panel as work-disjoint, nested sessions within work, crossed work×performer, crossed additional session axis, ensemble/set-valued membership, or insufficiently identified;
- reject missing/duplicate record IDs, missing work/performer/session locators, malformed performer sets, and unexpected schema keys;
- canonicalize record and performer order before computing a design digest;
- never treat a digest-shaped locator as identity authentication;
- never authorize a population interval from structural metadata alone.

The classifier recommends a candidate profile but always sets population-interval eligibility to false. Work-disjoint or nested-session structure is only a candidate for #14019's source-work profile when independent-work sampling is established externally. Crossed performers map to the still-research-only crossed profile; shared session axes and ensemble membership remain descriptive-only until their estimands and inferential methods are separately qualified.

Twelve standard-library tests cover work-disjoint, nested, crossed performer, crossed session, ensemble membership, missing session, duplicate record ID, row-order invariance, and the digest-versus-authentication boundary.

This is a research intake tool, not a production identity or consent verifier.


## Boundary with independent annotator sampling

The sampling-panel v1 schema in this PR classifies performance-side source-work, performer, session and ensemble locators. It **does not model annotator identity or annotation-panel sampling** and must not be used to imply that annotation dependence has been resolved.

The adjacent temporal annotation modules already provide reusable concepts:
- temporal_consensus.rs preserves each independent annotator record and scores one prediction against each reference through the canonical scorer; it does not synthesize consensus.
- temporal_reliability.rs reports nominal disposition Krippendorff alpha and pairwise interval agreement separately; it does not compute source-work population intervals or unitizing alpha.

For property-relative identity, #14030 owns the task-specific annotation receipt, query/arm randomization, independent rater records, ambiguity/disagreement and set-valued relation adapter. It should compose the existing independent-annotation pattern while adding its own source-work/performer/task provenance, not duplicate the generic temporal scorer.

A confirmatory panel may contain at least three distinct dependence dimensions:
1. source work / composition;
2. performer / ensemble / recording session;
3. annotator / panel / recruitment cohort.

A large number of ratings is not a large number of independent works or independent musicians. The next confirmatory design should either recruit disjoint work/performer/annotator cohorts for the corresponding generalization claim, or qualify a pre-registered multiway work × performer × annotator model against known-answer simulations. Until that design exists, report per-annotator results and reliability descriptively, retain disagreement, and do not turn annotation count into population sample size.
