# STRESS-CASCADE-001 — Multi-stressor interactions and ecological recovery

**Version:** 1.0.0  
**Status:** benchmark contract and synthetic fixtures proposed; no empirical multi-stressor model evaluated  
**Owner:** `symthaea-ecology` research programme  
**Tracking issue:** #14532  
**Dependencies:** REL-ECO-001 evidence contract (#14496), REL-ECO-002 observation / temporal-network contract (#14502), POLL-FUNC-001 (#14526), VARROA-RESILIENCE-001 (#14504)

## Executive decision

The field needs to move beyond single-pressure narratives and additive threat scores, but it must not assume that multiple pressures are necessarily synergistic.

STRESS-CASCADE-001 treats multi-stressor ecology as a **context-bound response surface**. It asks whether stressors combine additively, synergistically, antagonistically, sequentially, cumulatively or through thresholds—and for which outcome, organism, life stage, site and time scale.

A pair of stressors can be additive for abundance but synergistic for reproduction, or antagonistic for one species and synergistic for another. Interactions are measured outcomes, not default assumptions.

## Why this programme is timely

- A global synthesis of 681 crop fields reported negative associations of both pesticide hazard and lower semi-natural habitat with wild-bee abundance and richness; pesticide hazard additionally reduced functional and phylogenetic diversity. The effects on abundance/richness were additive in this dataset, demonstrating why we should not presume synergy. (Nature Ecology & Evolution, DOI 10.1038/s41559-025-02924-z.)
- A 2026 analysis of 3,129 vertebrate population time series found interacting threats associated with faster declines. It is a methodological comparator, not a bee-specific effect estimate or a causal result transferable to agricultural pollinators.
- A 2026 perspective on climate–land-use interactions highlights inconsistent terminology and methods that make cross-study synthesis difficult (DOI 10.1111/geb.70322).
- A 2026 expert Delphi process ranked 29 mitigation options across four managed-bee case studies. Flower patches, farmer incentives, reducing spray frequency and reducing spray drift were among perceived promising options. Expert consensus is useful for prioritization but is not a substitute for measured intervention efficacy.
- A 2026 ecotoxicology review emphasizes species-specific sensitivity, overlooked exposure pathways and transformation products that are poorly represented by single-species acute-lethality screens.

The shared gap is not simply the absence of more variables. It is the shortage of well-defined exposure contrasts, comparable response scales, study designs with adequate replication, and out-of-domain validation.

## Paradigm shift: a response surface, not a score

For each declared outcome (Y), estimate the marginal effects and interaction contrast on a predeclared scale. For two binary stressor indicators, a simple difference-in-differences interaction contrast on the absolute response scale is:

`I_{AB}=Y_{11}-Y_{10}-Y_{01}+Y_{00}`.

This is not a universal interaction definition. For counts, rates, survival, logit outcomes or time-to-event data, the response scale and estimand must be justified and declared. An interaction on the log-odds scale is not the same as an interaction on the risk-difference scale.

Each result must report:
- outcome and response scale;
- stressor definitions, values, units and time windows;
- marginal effects and interaction estimate;
- uncertainty interval and model assumptions;
- site / season / taxon heterogeneity;
- missingness, overlap and identifiability limits;
- whether the result is observational, quasi-experimental, randomized, simulated or forecast.

Do not publish an opaque "total stress" score that lets one pressure compensate numerically for a critical harm elsewhere.

## Stressor dimensions

Candidate factors include habitat quantity / quality / fragmentation, floral-resource continuity and nutritional diversity, chemical exposure, temperature extremes, drought, parasite / pathogen burden, managed-bee density, land-use changes and phenological mismatch.

These are not interchangeable proxies:
- a land-cover metric is not direct habitat quality;
- pesticide hazard is not measured organism exposure;
- a pesticide residue is not internal dose or toxic effect;
- a Varroa count is not viral burden;
- flower visitation is not direct pollen delivery;
- a weather-station maximum is not an organism's microclimate exposure.

The exposure schema records measurement basis and provenance, and does not convert proxies into direct measurements.

## Benchmark scenario suite

1. **Additive null:** both stressors act independently on the declared scale.
2. **Synergistic:** joint response exceeds the additive expectation.
3. **Antagonistic:** joint response is weaker than the additive expectation.
4. **Compensation / masking:** nutrition, management or resource availability buffers another exposure.
5. **Threshold:** a small added pressure crosses a predeclared biological threshold.
6. **Sequential / lagged:** timing and order of exposures matter.
7. **Cumulative / repeated pulses:** exposure history matters even where peak values match.
8. **Trait heterogeneity:** body size, nesting strategy, life stage or lineage changes the response.
9. **Cross-outcome divergence:** abundance is stable while reproduction, functional diversity, interaction structure or service changes.
10. **Intervention trade-off:** the target endpoint improves while non-target or another ecological endpoint worsens.
11. **Recovery / rebound:** the system does not recover immediately when a stressor is reduced.
12. **Domain shift:** the response surface changes across farms, seasons, habitats or populations.

The synthetic oracle separates scenario truth from the observational input representation. These public fixtures are transparent sanity cases, not a blinded leaderboard. A future confirmatory benchmark needs sealed held-out scenarios and independently curated empirical datasets.

## Model ladder and falsification

- **B0:** persistence / seasonal-naive reference.
- **B1:** single-stressor or additive-only model.
- **B2:** appropriate hierarchical GLM/GLMM, occupancy or state-space reference.
- **B3:** preregistered pairwise-interaction model.
- **B4:** nonlinear response surface / threshold model.
- **B5:** existing `symthaea-ecology` mechanistic model where assumptions fit.
- **B6:** coupled / more complex model only if it improves held-out predictive and decision quality.

Do not add interactions merely because the data permit fitting them. Pre-register a small mechanistic set, shrinkage / multiplicity control and sensitivity analyses. If stressor exposures are too collinear or have insufficient common support, report the interaction as non-identifiable rather than extrapolating.

## Causal and sampling design

- Match the independent unit to treatment assignment: farm, plot, apiary or landscape, not the number of racemes, bees, traps or frames.
- Prefer natural experiments, habitat restoration contrasts, practice changes and repeated monitoring where deliberate exposure would be unethical.
- Use factorial or fractional-factorial designs only where lawful, ethical and justified; do not expose pollinators to harmful conditions merely to fill a matrix.
- Use BACI, matched controls, stepped implementation or cluster randomization where feasible.
- Record spillover, movement, co-interventions, management changes and intervention fidelity.
- Apply spatial / temporal holdouts; never randomly split correlated observations from the same farm, colony, sensor burst or time series across training and test sets.
- Report sample-size / power constraints and the covariance structure of exposures.

## Benchmark metrics and stretch targets

The target is not one headline (R^2). After pilot data and power analysis, preregister:
- 90–98% empirical coverage for nominal 95% interaction-effect predictive intervals on held-out sites / seasons;
- calibration slope 0.9–1.1 where sample sizes support meaningful estimation;
- superiority over the strongest applicable additive baseline on proper scores (CRPS, log score or Brier as appropriate), with site / season bootstrap uncertainty;
- >=90% sensitivity for synergistic / antagonistic synthetic oracle cases, with <=5% false interaction discovery under designated additive / null controls;
- reliable direction and interval recovery across prespecified taxon / trait / site strata;
- no intervention preference that violates a preregistered non-target-harm ceiling;
- recovery time, reversibility, cost and rebound reported separately.

These are aspirational targets. They must be frozen only after pilot prevalence, exposure covariance, unit of replication, power and response scale are specified.

## Architecture / ownership

- REL-ECO-001 owns evidence status, provenance and the overall benchmark framework.
- REL-ECO-002 owns temporal interaction snapshots and network rewiring diagnostics.
- Existing `symthaea-ecology` owns analytic response models and benchmarks.
- Existing `symthaea-alife` may supply individual-based synthetic ground truth when individual behaviour / inheritance matters.
- Existing Futures observation firewall separates hidden truth from model-visible observations.
- POLL-FUNC-001 owns the pollinator sensing-to-function evidence chain.
- VARROA-RESILIENCE-001 owns managed-bee phenotype / genotype research.

Do not add another ecology engine, graph database, causal-inference platform or evidence lake.

## Non-goals / claim ceiling

No universal stress score; no assumption of synergy; no intervention recommendation from synthetic data; no deliberate harmful exposure; no withholding of standard-of-care disease management; no environmental release authorization; no claim of field efficacy from simulation alone.

## References

- Pesticides and habitat loss additively reduce wild bees in crop fields: https://www.nature.com/articles/s41559-025-02924-z
- Halting predicted vertebrate declines requires tackling multiple drivers of biodiversity loss: https://pmc.ncbi.nlm.nih.gov/articles/PMC12893280/
- Interacting Effects of Climate and Land Use on Biodiversity: https://doi.org/10.1111/geb.70322
- Options for mitigating multi-stressor interactions on managed bees in European agricultural landscapes: https://doi.org/10.1038/s41598-026-73031-7
- Ecotoxicology in the Context of Biodiversity Loss: https://pmc.ncbi.nlm.nih.gov/articles/PMC13262040/
