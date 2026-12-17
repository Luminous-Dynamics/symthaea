# REL-ECO-001 — Relational Ecology and Evidence-Gated Intervention

**Status:** Research proposal / documentation-only foundation  
**Date:** 2026-12-17  
**Owner candidates:** symthaea-ecology, symthaea-alife, symthaea-futures-symtropy, symthaea-earth-system  
**Related:** #14495 (tracking issue), #7051, #6146, #8016, #10852

## Abstract

REL-ECO-001 proposes a reusable research and assurance framework for studying ecological relationships and evaluating interventions. It treats ecological interactions as context-dependent empirical processes, not permanent moral categories. Its central question is:

> Which intervention, in which ecological and temporal context, produces a durable improvement in specified ecological functions and welfare-relevant outcomes, with what uncertainty, costs, reversibility and non-target effects?

The programme is not a universal cooperation optimizer, not a new monolithic ecosystem simulator, and not an eradication programme. It does not assume that all parasitism is harmful, that all mutualism is stable, that ecological stability is inherently desirable, or that maximizing one aggregate score is a scientifically or ethically adequate objective.

## 1. Paradigm shifts

### 1.1 From organism labels to context-bound relationships

A taxon should not receive a timeless "good", "bad", "cooperative" or "parasitic" score. Represent an observed or inferred interaction with explicit roles, context, scale, evidence class, uncertainty and effects.

The same biological relationship can have different consequences across hosts, seasons, ecological communities and evolutionary timescales. Distinguish:
- interaction type from its measured outcome;
- host / resource / partner role from moral judgment;
- individual effects from population, community and ecosystem effects;
- short-run effects from delayed and evolutionary effects;
- target effects from non-target effects;
- observed links from inferred, imputed or simulated links.

### 1.2 From maximum cooperation to bounded beneficial coupling

Cooperation is one ecological strategy, not a universal optimum. Competition, predation, parasitism, commensalism and mutualism can all shape ecosystem function. We should measure when an interaction supports or undermines specified functions and when relationships can adapt or rewire.

Reuse the graceful-degradation principle in #6146: a beneficial dependency must be explicit, bounded and have a failure/fallback profile. Do not force all species or services into tightly coupled relationships.

### 1.3 From static biodiversity to dynamic interaction networks

Node counts alone do not describe ecological function. Measure interaction links, strengths, timing, partner availability, network structure, functional redundancy and observed rewiring after disturbance. Do not assume a lost link is instantly replaced by the most likely partner; that is a testable hypothesis with a time cost and possible failure.

### 1.4 From prediction to causal intervention evidence

Forecasting a decline does not establish that a proposed intervention will work. Compare intervention and control conditions, record implementation fidelity and exposure, preregister outcomes, and independently analyze non-target effects. Simulations can screen hypotheses; they cannot qualify field outcomes.

### 1.5 From eradication as a default to proportionate, reversible control

Eradication can be justified for a harmful invasive or disease-vector population when it is feasible, lawful and supported by a target-specific risk assessment. It is not a general goal for every parasite, predator or competitor. Compare no-action, prevention, habitat change, host resilience, biological control, integrated pest management, suppression and eradication. Prefer the least harmful effective intervention, with explicit reversal / stopping criteria.

### 1.6 From scalar flourishing to non-substitutable evidence

Do not compress species persistence, non-target harm, habitat integrity, disease burden, crop function, welfare and costs into one scalar. Report a vector and Pareto trade-offs. Critical safeguards cannot be offset by gains elsewhere. "Unknown" must remain unknown.

## 2. Existing Luminous ownership — reuse, do not duplicate

| Existing owner | Existing capability | Declared boundary to preserve |
|---|---|---|
| `crates/domains/symthaea-ecology` | Analytic population, competition, predator-prey, epidemic, biodiversity, trophic and metapopulation baselines | Many models are deterministic or reduced-order; current diversity summaries omit taxa, traits, detectability, sampling effort and causal interaction structure. |
| `crates/domains/symthaea-alife` | Individual organisms, FEP-driven perception/action, heritable traits, mutation, reproduction and agent interactions | The current predator-prey model explicitly says its energy gain and prey removal are correlated but not mass-conserving; keep that limitation visible. |
| `crates/domains/symthaea-futures-symtropy` | Scenario-specific hidden-ground-truth / observation firewall | Only the declared observation type crosses the firewall. Preserve missingness and visibility policy; do not leak true state to forecasters. |
| `crates/domains/symthaea-earth-system` | Climate driver boundary with time, units, source-model and uncertainty metadata | Keep exact time alignment, units, model identity and uncertainty when adapting climate inputs to ecological models. |
| #7051 | Institutional ecology: switching, coexistence, lock-in and alternative adoption | Human institutions remain a separate domain; biological pest-control analogies do not justify coercion or dehumanization. |
| #6146 | Symbiotic infrastructure and bounded beneficial coupling | Nature benefits require ecological evidence; no universal symbiosis score. |
| #8016 | Evidence-gated environmental observation / intervention and ecological risk | Reuse its observation-first, fail-closed, non-target and claim-ceiling pattern. |
| #10852 | Separation of empirical viability and normative conclusions | Empirical or thermodynamic facts do not by themselves prove moral obligations. |

This RFC does not add a second ecology solver, a second population genetics system, a new evidence ledger, or a duplicate institution model. New components must be justified by a concrete unmet requirement and an owner review.

## 3. Research work packages

### REL-ECO-001A — Interaction evidence contract

Define a versioned, machine-readable record with:
- taxon concepts and stable identifiers, including unresolved / provisional identifications;
- interaction label, evidence class, direction and role semantics;
- location, coordinate reference, spatial scale, time, life stage and environmental context;
- sampling method, effort, detectability and observer / instrument / model identity;
- measured outcomes, uncertainty and missingness;
- source licence, dataset snapshot, protocol, model and provenance digest.

An observation is not automatically a verified interaction. An inferred network edge must never be silently promoted to an observed edge. "Not detected" is not "absent".

### REL-ECO-001B — Model cards and analytical oracles

Retain existing analytic models as baselines. Where a material gap remains, propose narrowly scoped candidates:
- stage-structured host–parasite dynamics with density dependence and host response;
- vector–pathogen–host transmission with explicit vector competence and spatial structure;
- saturating mutualism / facilitation with partner dependence and resource trade-offs;
- dynamic interaction networks with link loss, delayed rewiring, species addition and incomplete observation;
- eco-evolutionary trait dynamics where fitness trade-offs and inheritance mechanisms are explicit.

Every model card must define equations or executable semantics, units, parameter sources, assumptions, validity domain, invariants, uncertainty, calibration, known failure modes and external comparators. Avoid generic models whose parameters have no defensible interpretation.

### REL-ECO-001C — Individual-based and evolutionary experiments

Use `symthaea-alife` only where individual decisions, interactions, heterogeneity or heritable traits matter. Compare it with analytic baselines under matched assumptions. Include:
- selection vs neutral inheritance controls;
- environmental and demographic stochasticity;
- spatial structure and dispersal only when implemented and validated;
- host resistance vs tolerance as separate traits;
- parasite reproductive success and transmission as separate outcomes;
- multi-trait trade-offs and genetic diversity;
- multiple independent seeds and held-out parameter regimes.

Do not describe a simulated trait as a real biological mechanism without empirical validation.

### REL-ECO-001D — Observation and forecast qualification

Use the futures-laboratory observation firewall for hidden-ground-truth scenarios. Test:
- imperfect detection and false absences;
- taxonomic uncertainty and unresolved records;
- sampling-effort and observer bias;
- stale, duplicated, conflicting or revoked evidence;
- sensor failure and drift;
- site / season / host distribution shift;
- selective missingness and adversarial contamination.

Benchmark forecasters against persistence, seasonal-naive, GLM/GLMM, state-space and best applicable domain baselines. Evaluate proper scoring rules, interval coverage, calibration, decision utility and worst-stratum error.

### REL-ECO-001E — Intervention evaluation

Compare no-action, prevention, habitat restoration, host resilience, biosecurity, biological control, integrated pest management, targeted suppression and eradication where applicable. Require:
- target population and mechanism definition;
- legal / ethical / regulatory authority;
- predeclared control and stopping conditions;
- exposure and implementation-fidelity records;
- non-target taxa and ecosystem-function monitoring;
- resistance / adaptation monitoring;
- reversibility and exit plan;
- lifecycle cost and distribution of benefits / burdens;
- independent review.

No AI model, synthetic simulation, ledger receipt or dashboard may independently authorize a biological intervention.

### REL-ECO-001F — Separate human institutional ecology

Use #7051 for institutional switching, lock-in, power concentration, exit and interoperability. Do not describe people or human populations as parasites, pests or invasive species. Human institutional change must respect rights, consent, due process, accountable authority and peaceful mechanisms.

## 4. Initial case-study families

1. **Varroa / honeybee resilience:** mite reproductive success, colony survival, viral burden, host resistance and tolerance, treatment efficacy and acaricide resistance, queen / colony fitness, and non-target impacts. African honeybee populations are heterogeneous; do not generalize one population's resistance to all African lineages.
2. **Disease-vector interventions:** compare surveillance, habitat management, biological methods, population suppression and population replacement by vector, pathogen, geography and time. A result in one city is not a universal effect size.
3. **Pollination networks:** measure plant–pollinator interactions, pollen transfer and plant reproductive success, not visitation alone.
4. **Institutional ecology:** separately model switching costs, capture, lock-in, accountability and peaceful alternatives.

## 5. Benchmark and acceptance gates

The initial gates are proposed engineering targets, not measured results or universal scientific standards.

| Dimension | Initial gate |
|---|---|
| Evidence typing | 100% of records declare observed / inferred / simulated / forecast; zero silent promotion between classes. |
| Provenance | 100% of outputs bind exact data snapshot, protocol, source revision, model, parameters, seed and evaluator identity. |
| Unknown handling | Missing, stale, conflicting, out-of-domain or uncalibrated critical inputs return Unknown / Indeterminate, never a favorable intervention recommendation. |
| Analytic correctness | All applicable closed-form oracles, conservation laws, thresholds and limiting cases pass within predeclared numerical tolerances. |
| Observation quality | Report precision, recall, false-negative rate, detectability and calibration by taxon, site, season, life stage and method; no macro-average concealment. |
| Forecast superiority | On frozen held-out sites / seasons, outperform the strongest applicable baseline by a preregistered practical margin on a proper scoring rule, with no critical-stratum regression. |
| Causal effect | Require preregistered design, control rationale, repeated time points, treatment fidelity, effect sizes, uncertainty intervals and independent analysis. |
| Non-target effects | Every intervention reports measured non-target and ecosystem-function outcomes; missing values remain unknown, not zero. |
| Robustness | Test alternative model structures, parameter uncertainty, environmental shocks, observation bias and distribution shift. |
| Reproducibility | Exact source head, frozen fixtures, seeds, environment and independent evaluator receipt. Queued / skipped CI is not a pass. |

No scalar metric may trade away threatened-species persistence, non-target safety, habitat protection or evidence integrity.

## 6. How to compare with the state of the art

- **Varroa management:** compare monitoring-based IPM, treatment rotation / resistance management, brood-management tactics and host-resistance breeding. Do not benchmark against an imaginary "eradicate all mites" standard. Track colony outcomes and mite susceptibility longitudinally.
- **Vector control:** compare the strongest locally relevant surveillance and intervention combination. Report epidemiological endpoints and persistence as well as vector abundance. Do not extrapolate across vector species or regions.
- **Network ecology:** extend static node-removal analysis to measured link-strength change, delayed rewiring, partner availability, species addition and observation uncertainty. Distinguish mathematical resilience from observed ecosystem recovery.
- **Ecological forecasting:** compare against strong simple and statistical baselines on temporal and geographic holdouts. Superiority requires reproducible improvement, calibration and no hidden subgroup failures.
- **Field intervention:** compare matched outcomes and lifecycle costs, not just model accuracy or activity counts.

## 7. Non-goals and claim ceiling

- No environmental release of gene-edited organisms or gene drives under this programme.
- No unapproved pathogen exposure, invasive-species release, field treatment or collection of protected taxa.
- No blanket eradication objective.
- No presumption that all parasites, predators or competitors are harmful.
- No claim of field benefit from synthetic simulations, repository tests or AI confidence.
- No "ecosystem harmony" claim without specified functions and evidence.
- A passing software benchmark qualifies only the stated software semantics / synthetic domain. Field efficacy requires independent, lawful, prospective or properly reanalysed empirical evidence.

## 8. Immediate execution sequence

1. Freeze this owner map and schema before code changes.
2. Reproduce relevant existing analytic and agent-based baselines; preserve known limitations.
3. Validate the interaction-record schema against synthetic positive, negative, missing, stale and ambiguous fixtures.
4. Build a minimal benchmark for host–parasite and network-rewiring dynamics using existing owners first.
5. Add models only for documented gaps.
6. Run held-out synthetic tests, then use public datasets with licence and provenance review.
7. Seek independent ecological / taxonomic review before field-facing claims or interventions.

## 9. Research references

- 2026 Varroa acaricide-resistance and IPM review: https://doi.org/10.1016/j.cois.2026.101568
- 2026 repeated-exposure acaricide susceptibility field study: https://doi.org/10.1002/ps.71500
- African honeybee Varroa reproductive suppression: https://pubmed.ncbi.nlm.nih.gov/29661259/
- 2020 review of Varroa resistance and breeding: https://pmc.ncbi.nlm.nih.gov/articles/PMC7236208/
- 2026 five-year Yogyakarta Wolbachia dengue-control study: https://doi.org/10.1038/s41591-026-04306-9
- 2026 critical perspective on Wolbachia deployment: https://doi.org/10.1080/23744235.2026.2668001
- WHO Wolbachia evidence update, 11 June 2026: https://www.who.int/news/item/11-06-2026-wolbachia-based-interventions-for-dengue-control
- 2026 review of ecological-network rewiring: https://doi.org/10.1038/s44358-026-00175-3
- 2026 ecological network resilience / rewiring limitations: https://doi.org/10.1016/j.ecocom.2026.101176

The sources motivate focused questions and comparators; they do not qualify the proposed models or interventions.


## 10. Benchmark and evidence update — 17 December 2026

The first RFC established the work packages and safety boundaries. The following additions sharpen the comparison methodology:

- Ecological network rewiring must be decomposed into **topological change** and **interaction-strength change**. These are distinct mechanisms and require separate outcomes and validation.
- Use a task-specific network representation: potential vs realized interactions, and species-level vs functional-group networks. These answer different scientific questions.
- Report **relative, absolute and potential forecast limits** separately. The relative limit is when a forecast no longer beats its reference; the absolute limit depends on a preregistered decision tolerance; the potential limit is conditional on a perfect-model oracle and must not be passed off as field predictability.
- Compare models using a task-specific reference ladder and use temporal / spatial / taxonomic holdouts. Random row splits are not acceptable for repeated observations from the same site, colony or time series.
- Causal design choice should be proportional to the consequence and field constraints. A 2026 synthesis of more than 8,500 conservation studies found robust designs remain geographically uneven, particularly across Africa. Our programme should develop local capacity alongside sound design.
- For repeated interaction-data acquisition, use stable versioned GloBI data products or original contributor datasets, not repeated exploratory API harvesting. Keep source citations and licenses at the record level.

The open South African macadamia datasets are now listed in the dataset intake ledger. The 2023 and 2024 Dryad records specify CC0 licensing and contain pollinator, nut-set, environmental, bat-call and insect-observation materials. They are promising reanalysis inputs, but no raw-data reproduction is claimed in this update.

The 2025 African Apis DBR-variant study found seven of eight previously reported variants in sampled populations from Benin, Ethiopia and Uganda. This supports further genotype–phenotype study; it does not establish marker causality or colony-level resistance prediction.

The 2026 Southern California hybrid-bee study followed 236 colonies over four years and reported lower mite infestation compared with commercial stock, but colonies were treated when thresholds were exceeded and underlying data are available on reasonable request. It is a useful comparator, not evidence of untreated colony survival or an open benchmark dataset.

References and dataset access conditions are recorded in `BENCHMARK-PREREGISTRATION.md` and `rel-eco-data-intake-v1.csv`.
