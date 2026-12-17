# VECTOR-STEWARD-001 — Disease-vector control with ecological and health assurance

**Version:** 1.0.0  
**Status:** evidence framework and benchmark proposal; no local intervention evaluation  
**Owner:** ecology / public-health research interface  
**Tracking issue:** #14529  
**Dependencies:** REL-ECO-001 (#14496), REL-ECO-002 (#14502)

## Decision statement

The objective is not to minimize all mosquitoes. It is to reduce locally attributable disease transmission to a declared public-health target using the least harmful effective portfolio, while preserving non-target ecological function and monitoring durability, resistance, displacement and rebound.

The intervention target is a specific vector–pathogen–human transmission relationship in a defined location and season. Mosquito taxa are not interchangeable and vector status is not a moral or permanent property of an organism.

## Four separate outcome layers

1. **Entomology:** vector species composition, standardized abundance, developmental habitat, movement and seasonality.
2. **Pathogen ecology:** species-specific infection prevalence, validated vector competence, pathogen load and infectiousness where the evidence permits.
3. **Human health:** exposure, infection and clinical disease outcomes with valid denominators, case definitions and surveillance-coverage metadata.
4. **Ecological / operational:** non-target effects, ecosystem function, insecticide resistance, intervention coverage, costs, community acceptance, durability and rebound.

A reduction in trap counts is not itself proof of reduced disease transmission. A mosquito species detection is not proof of vector competence or pathogen infection. The health endpoint and ecological endpoint must be independently measured.

## Current technology and evidence maturity

### Population-genetic design

The 2026 review *Population Genetics-Informed Design and Deployment of Genetic Mosquito Control Strategies* describes how population structure, movement and local ecological conditions can influence sterile-insect, incompatible-insect, Wolbachia and genetic strategies. It emphasizes that genomic data alone cannot establish compatibility or predict field efficacy.

### Biological and genetic interventions

A 2026 systematic review of biological mosquito control reports more mature community-level epidemiological evidence for successful Wolbachia population modification and dengue reduction. In the review's evidence synthesis, CRISPR and gene-drive approaches remain supported predominantly by laboratory and contained experiments. This is a maturity comparison, not a universal ranking.

### Malaria intervention portfolio

A 2026 Nature Reviews Microbiology review discusses vector-targeted and pathogen-targeted approaches, including gene drives, microbial interventions and transmission-blocking methods, while highlighting open evidence gaps and necessary safeguards.

The conclusion for our programme: evaluate each technology against its intended health endpoint, operating context, regulatory maturity and non-target profile. Do not turn a new molecular mechanism into a field recommendation merely because it is technically possible.

## Intervention portfolio

The framework compares locally approved options against the local standard of care; it does not prescribe deployment.

| Portfolio family | Evidence / evaluation questions |
|---|---|
| Environmental management and habitat modification | Does it reduce the relevant vector habitat without damaging wetlands, freshwater function or non-target taxa? |
| Larval-source management | Is the target habitat correctly identified, accessible and seasonally persistent? |
| Registered chemical control | Is the product locally authorized and effective against the target population? Are resistance, exposure and non-target effects monitored? |
| Biological larval/adult control | Is the mechanism species/context-specific, locally approved, and its non-target profile measured? |
| Wolbachia-based approaches | Is the locally relevant vector compatible, is establishment / persistence measured, and is the human epidemiological endpoint evaluated? |
| Sterile / incompatible insect approaches | Are stock quality, mating compatibility, coverage, immigration and persistence independently monitored? |
| Self-propagating genetic approaches | Remain a separate contained-research and governance domain; this issue does not design or authorize release. |

The portfolio can include more than one measure. A combined strategy should be evaluated for complementarity, redundancy, conflict, cost and unintended displacement.

## Measurement contract and data governance

Reuse REL-ECO-001 interaction-observation evidence semantics and REL-ECO-002 temporal snapshots for ecological relationships. Add health-specific source records only where required; do not create a second graph database.

Every entomological record should preserve:
- species / taxonomic concept, identification confidence and unresolved state;
- capture method, trap type, deployment duration, placement, sampling effort and missed periods;
- life stage, sex where reliably determined, and environmental conditions;
- vector infection / pathogen assay, method, sensitivity/specificity, batch and detection limits;
- site, spatial boundary, sampling date and time, season and source provenance.

Every human-health series should preserve:
- case definition and diagnostic method;
- numerator, denominator and catchment population definition;
- surveillance coverage, care-seeking/reporting changes and testing availability;
- intervention timing and coverage, other concurrent interventions and temporal lag;
- privacy controls and aggregation that protects individuals and vulnerable communities.

Missing sampling effort is not a zero catch. An undetected vector is not local extinction. An unreported clinical case is not necessarily absence of infection.

## Benchmark design

### Entomological endpoints

- Species-specific abundance per standardized trap-night / trap-hour.
- Vector-to-nonvector composition and uncertainty.
- Infection prevalence with assay uncertainty.
- Insecticide-resistance phenotypes and genotypes with method provenance.
- Movement / immigration and rebound where relevant.
- Non-target sentinel groups and ecological functions.

### Epidemiological endpoints

- Primary clinical incidence / infection endpoint defined by public-health authorities.
- Absolute and relative effect, uncertainty interval, and surveillance coverage.
- Lagged and spatially mediated effects; neighbouring areas and spillovers.
- Seasonal and secular trends and concurrent interventions.
- Disease severity / hospitalization only where reliable and ethically accessible.

### Ecological and operational endpoints

- Sentinel non-target taxa and abundance / occupancy with effort metadata.
- Non-target effects on aquatic and terrestrial communities where relevant.
- Ecosystem service changes, including pollination and trophic interactions where measurable.
- Intervention coverage, fidelity, uptime, cost per protected person, durability and resistance evolution.
- Community consent, acceptance, complaints and grievance resolution.

### Study designs

Prefer cluster randomization where ethical and feasible. Where not feasible, preregister controlled interrupted time series, matched areas, BACI or other observational designs with explicit assumptions and sensitivity analyses.

Declare three units separately:
- intervention-assignment unit (often neighbourhood / cluster);
- epidemiological unit (person / household / catchment);
- entomological / ecological sampling unit (trap / site / transect / habitat).

Account for spatial interference: mosquitoes move, interventions spill over, and nearby control areas may not be independent. Do not count traps as independent intervention clusters.

## Model and decision benchmarks

- Species identification: taxonomic precision / recall, calibration, abstention and field-domain transfer.
- Vector-infection classification: sensitivity/specificity, predictive value at field prevalence, calibration and assay error.
- Disease forecasting: proper scoring rules (Brier / log score), calibration, coverage and skill versus seasonal-naive / persistence / current public-health baselines.
- Intervention effects: cluster-aware absolute risk difference, uncertainty, robustness to missingness and spillover assumptions.
- Portfolio decision: expected health benefit, ecological harm, cost, reversibility, durability and uncertainty reported separately; do not hide trade-offs in one opaque scalar.
- Out-of-domain regions and new seasons are held out; no random record-level splits across repeated site/time series.

Stretch goals are not frozen before local baseline data exist. Acceptance requires calibrated disease-risk forecasts that beat the best applicable public-health baseline on independent time / region holdouts, demonstrated clinical benefit under an appropriate design, and measured non-target effects within authority-approved bounds.

## Governance and safety boundaries

- Public-health authorities and affected communities define the health objective, acceptable risk and monitoring.
- All chemical / biological interventions must follow local authorization and professional oversight.
- No blanket eradication or extinction objective for mosquito taxa.
- No self-propagating genetic intervention design, optimization or field release under this issue.
- No claim of disease reduction from entomological counts alone.
- No release decision based solely on genomic data, synthetic simulation or model output.
- Any future prospective field trial needs separate permissions, clinical / public-health governance, ecological review, preregistration and stopping criteria.

## References

- *Population Genetics-Informed Design and Deployment of Genetic Mosquito Control Strategies* (2026): https://pmc.ncbi.nlm.nih.gov/articles/PMC13804988/
- *Genetic Modification Technologies and Microbial Interventions for Mosquito Control* (2026): https://pubmed.ncbi.nlm.nih.gov/42925570/
- *Mosquito-based malaria control through genetic, microbial and immunological innovations* (2026): https://www.nature.com/articles/s41579-026-01382-z
- REL-ECO-002 observation / evidence contract: #14502
