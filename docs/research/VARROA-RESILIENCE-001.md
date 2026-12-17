# VARROA-RESILIENCE-001 — African Apis host resistance and tolerance validation

**Version:** 1.0.0  
**Status:** research protocol proposal; no local colony cohort or phenotype data acquired  
**Owner:** ecology / bee-health research  
**Tracking issue:** #14504

## Executive decision

The research question is not "which African bee is Varroa-proof?" It is:

> Which locally documented host traits, genetic variants, management practices and environmental contexts predict lower parasite success and/or better colony condition under measured Varroa exposure, and do those relationships hold in independent apiaries and seasons?

This separates **resistance** (the host reduces parasite establishment, reproduction or population growth) from **tolerance** (the host maintains health and performance at a given parasite burden). Both matter; they are not interchangeable and must not be collapsed into a single resistance label.

No queen, colony, subspecies or marker is presumed superior. No treatment is withheld to create an infestation contrast. No gene-edited organism, gene drive, deliberate pathogen challenge or cross-region release is in scope.

## Evidence position and SOTA context

### African DBR candidate variants (2025)

Gebremedhn et al. examined variants associated with drone-brood resistance / suppressed mite reproduction in bee samples from Benin, Ethiopia and Uganda. The study reports seven of eight previously identified candidate variants in sampled African populations and significant allele-frequency differences between sampled populations. The authors explicitly identify genotype–phenotype association as necessary follow-up. This is evidence of variant occurrence and population variation, **not** evidence that the markers predict colony-level resistance in South Africa or any other untested region.

### Southern California hybrid population (2026)

Chong-Echavez and Baer monitored 236 hybrid and commercial colonies over four years and analysed repeated colony inspections. Their Californian hybrid population was a mixture of Western European, Eastern European, Middle Eastern and African ancestry, not a pure African subspecies cohort. The study reports lower mite infestation and less frequent threshold exceedance in the hybrid group; treatment was still administered when intervention thresholds were exceeded. The article says data are available from the corresponding author on reasonable request. This is a strong longitudinal comparator for study design, not a directly transportable African effect estimate or proof of untreated colony survival.

### Management evidence (2026)

A Central European field comparison evaluated four season-long management strategies. It reported that intensive drone-brood removal suppressed seasonal mite population growth; outcomes depended on treatment strategy and season. Colony performance measures were broadly similar across treatment arms, while the honey-yield comparison was limited by treatment-group size. The result is geographically and operationally conditional, not a South African prescription.

A 2026 meta-analysis of 15 studies reported declining acaricide effectiveness with active treatment history and did not find that rotation or mixtures improved mite mortality in its synthesis. This motivates recording exact treatment history and measuring efficacy; it does not justify discontinuing required control.

A large Central European beekeeper survey analysed 8,655 responses covering 171,756 colonies and found that best-associated strategies varied by country and apiary scale. This reinforces the need for context-specific, longitudinal management data rather than one universal treatment recipe.

## Core causal model

The minimum causal picture is:

`Host lineage / genotype` + `queen and colony age` + `apiary environment` + `brood availability` + `management` + `treatment history`
→ `mite exposure and reproduction`
→ `mite burden and viral transmission`
→ `colony health, productivity and survival`.

Feedback matters: mite burden triggers treatment; treatment changes later burden; colony weakness can change brood availability and management; colony survival determines which colonies remain observable. Therefore:
- Treatment is a time-varying exposure and a response to measured burden, not a simple baseline covariate.
- Colonies that survive without recorded treatment can be subject to survivor and selection bias.
- A genotype association may reflect population structure, relatedness, management or geography.
- A low mite count can reflect treatment, reduced brood, absconding, recent swarming or poor sampling, not host resistance alone.

The observation record must retain the date, effort, method, detection status and uncertainty of every measure.

## Phenotype ontology

### Resistance traits — measure parasite success

1. **Adult-bee infestation trajectory:** standardized mite count per sampled adult-bee denominator, repeated through brood and seasonal cycles.
2. **Brood-cell infestation:** infested capped-cell fraction under a declared sampling method and cell type.
3. **Suppressed mite reproduction (SMR):** proportion of foundress mites with no viable reproductive output under a validated scoring definition.
4. **Drone-brood resistance (DBR):** a specific brood-context phenotype; never use it as a synonym for all Varroa resistance.
5. **Varroa-sensitive hygiene (VSH):** removal of appropriately defined mite-infested brood.
6. **Recapping:** brood-cell opening and resealing, scored separately from removal and validated for observer agreement.
7. **Grooming / mite removal:** standardized evidence of grooming and recovered damaged mites, with assay sensitivity and observer protocol recorded.
8. **Brood attractiveness / host selection:** optional mechanistic assay, kept separate from colony-level mite burden and reproductive success.

### Tolerance traits — measure host outcome conditional on burden

- Adult worker population / occupied frames under a consistent method.
- Brood area and brood-stage profile.
- Queen status, supersedure and brood continuity.
- Colony survival / viability, with absconding, management interventions and censoring distinguished.
- Virus burden and disease signs under validated laboratory protocols.
- Honey or other production endpoints where management and harvest are recorded.
- Physiological condition measures only where validated, ethically sampled and interpretable.

Tolerance is estimated by modelling colony condition as a function of parasite burden, time, treatment and confounders. It is not "high survival" reported without contemporaneous mite burden.

## Minimum observation record

A colony-season panel should include:

- Stable `colony_id`, `apiary_id`, date/time and location precision policy.
- Queen ID, queen origin / lineage, replacement date, known pedigree and uncertainty.
- Population / subspecies / hybrid ancestry as a measured classification with method, not assumed from geography.
- Sampling protocol/version, sample size/effort, examiner, detection method and raw counts.
- Adult-bee infestation and denominator; brood infestation and cell denominator; cell type and brood-stage information.
- SMR/DBR, VSH, recapping and grooming scores with assay details and inter-rater checks.
- Colony strength, brood area, queen status, productivity and survival outcome.
- Treatment agent/category, application date, method, dose/rate as lawfully captured, treatment duration, adherence, pre/post infestation measurement and stated trigger.
- Brood availability, swarming, split/merge, feeding, hive type, comb age and other management events.
- Apiary density / neighbouring colony context, forage/habitat, climate/season and known pesticide exposure where available.
- Viral/pathogen assays, lab method, batch, detection limit, quality-control status and permissions.
- Provenance, data owner, license/consent, source record, transformations and checksum.

Do not encode "not measured" as zero. Distinguish `not_sampled`, `sampled_not_detected`, `measured_zero`, `missing`, and `not_applicable`.

## Study design

### Phase A — retrospective data and protocol harmonization

1. Find lawful longitudinal colony records and standardize them to the minimum record above.
2. Obtain candidate DBR genotype assay definitions and allele coding from the 2025 study; document the exact variant reference build and assay.
3. Request access to relevant colony-level records where available; the California paper's data are request-only, not a public dataset.
4. Do not combine records with incompatible mite sampling methods or different denominator definitions without an explicit measurement bridge.

### Phase B — local prospective observational cohort

- Recruit apiaries across locally relevant ecological and management contexts, with permissions and independent bee-health oversight.
- Follow colonies repeatedly across seasonal brood cycles and more than one season where feasible.
- Sample colonies within apiaries; retain queen-lineage and relatedness information.
- Apply established local standard-of-care treatment thresholds and rescue criteria. No colony is left untreated to create a control group.
- Record before/after treatment measurements and exact treatment history.
- Include apiaries with different management approaches only where there is overlap in context; otherwise treat management and geography as confounded.
- Calculate sample size from pilot estimates of between-colony, apiary and repeated-measure variance, phenotype repeatability, target detectable association and multiple-testing burden. Do not select an arbitrary colony count before those inputs exist.

### Phase C — genotype / phenotype association

- Genotype candidate DBR variants and, if justified, additional markers under a validated assay and reference build.
- Model ancestry, population structure and relatedness; use appropriate mixed models / kinship terms.
- Estimate variant effects on specific phenotypes (e.g. SMR) before any claim about survival or overall colony resistance.
- Correct for multiple testing and distinguish exploratory associations from confirmatory tests.
- Report allele frequencies and uncertainty by population; protect local population identity and avoid inferring ancestry from a label alone.

### Phase D — independent prediction

Compare the following models:
1. Management / apiary / season baseline.
2. Candidate-marker-only model.
3. Repeated phenotype-only model.
4. Genotype + phenotype + environment + treatment-history model.

Validation splits must hold out entire apiaries and later seasons. Randomly splitting repeated colony records across train/test is leakage and is not acceptable. Report performance for each population context, not only a pooled score.

## Benchmarks

### Measurement validity

- Inter-rater agreement and repeatability for VSH, recapping, grooming and SMR/DBR are measured before association testing.
- Missingness, protocol deviations and detection limits are explicit.
- Candidate genotype assays have blinded controls and reported call rate / concordance.

### Predictive validity

- Continuous infestation trajectories: MAE/RMSE plus calibration of predictive intervals.
- Colony viability / threshold exceedance: Brier score, log loss, calibration slope/intercept, PR-AUC where outcomes are imbalanced, and sensitivity at a predeclared operational risk threshold.
- Compare against management-only and site/season baselines; report net benefit or decision utility only after costs of false negatives and false positives are declared.
- Report held-out-apiary and held-out-season results separately.
- No single AUC or percentage accuracy is sufficient.

### Breeding-use gate

A candidate marker or phenotype becomes eligible for breeding research only after:
- independent genotype–phenotype replication;
- demonstrated multi-season and multi-apiary stability;
- no unacceptable colony-health, productivity, temperament, inbreeding or diversity trade-off;
- local bee-health and conservation review;
- a documented strategy for preserving population diversity.

No marker alone is a selection rule. No claim of causality without functional evidence.

## Eusocial GWAS design: queen, worker and colony-level effects

A new 2026 *Scientific Reports* design study identifies a major methodological issue for colony-level honey-bee genetics: the phenotype is expressed by the colony, while genotype measurements may come from queens, workers, drones or pooled workers. Those sources capture different direct and indirect genetic contributions.

Fikere et al. (2026), DOI https://doi.org/10.1038/s41598-026-51476-0, evaluated 432 simulated honey-bee GWAS scenarios. Their design varied sample sizes (100, 500, 1,000 and 1,600), QTL number, marker density, heritability and genotyped caste. They report that combining queen and worker components increased statistical power by over 40% in their simulation scenarios. Their results suggest sample sizes above 1,000 for many low-heritability scenarios, but these are **simulation-specific study-design findings for a honey-yield trait**, not a universal sample-size requirement or a Varroa-resistance effect estimate.

The study used 1,625 worker whole-genome sequences representing 980 colonies and retained 342,491 SNP markers after quality control. Its data are linked to Dryad DOI 10.5061/dryad.j3tx95xpg, EVA project PRJEB112074 / analysis accession ERZ29311177, and the authors' code repository https://github.com/DrMulusewFikere/BeeGWAS. These resources are methodological comparators; their honey-yield phenotype does not establish Varroa-resistance biology.

This changes the proposed design in five ways:

1. **Separate direct and indirect effects.** Where feasible, model worker genetic effects, queen genetic effects and their covariance. Do not assume that queen genotype alone represents the colony phenotype. Worker genotype or pooled-worker data must retain sampling strategy and within-colony patriline composition.
2. **Represent polyandry and colony structure.** Record queen lineage, mating / sire information where known, relatedness and apiary structure. The colony is the phenotype unit; individual genotypes are nested genetic contributors, not independent colony replicates.
3. **Power the actual trait.** Before recruiting a cohort, simulate power and false-discovery rate for the planned Varroa phenotype using pilot heritability / repeatability, allele-frequency spectrum, marker density, expected polygenicity, colony relatedness, mating structure and missingness. Use the published 1,000-colony result as a reference point only.
4. **Compare association and prediction.** Evaluate single-marker GWAS, multi-locus / mixed-model association, queen-only, worker-only and queen+worker models, plus genomic prediction (e.g. GBLUP / Bayesian genomic models where appropriate). Report discovery and prediction as distinct tasks.
5. **Validate population transfer.** Hold out whole apiaries, seasons and genetic backgrounds. Report calibration, prediction slope, error and rank stability in each held-out stratum. Do not describe a discovery locus as a breeding predictor without independent prospective validation.

For the 2025 multi-ancestry Varroa GWAS, NCBI BioProject PRJNA1083455 exposes raw sequence reads (1,623 SRA experiments and 1,514 BioSamples; NCBI reports approximately 5.96 TB). The study describes pooled DNA from 500 workers per colony across more than 1,500 colonies and three genetic backgrounds. This is a potentially valuable reproduction resource, but raw-read scale, pool design, phenotype availability, variant-build harmonization and access/compute requirements must be assessed before any acquisition or analysis. Pooled worker reads do not automatically provide individual queen genotypes or a directly identifiable queen–worker model.

The key acceptance gate is not “more than 1,000 colonies” by itself. It is a preregistered, trait-specific design showing acceptable power and false-discovery control under plausible architecture, followed by independent apiary / season validation.

## Safety and stewardship constraints

- Continue legal, evidence-based standard-of-care Varroa management; this programme is not a treatment guide.
- No experimental withholding of treatment, no deliberate colony collapse, and no deliberate mite / virus challenge under this issue.
- No movement or release of queens or colonies across ecological regions for this study.
- No environmental release of gene-edited bees or gene drives.
- Preserve provenance and local genetic diversity; avoid replacing heterogeneous local populations with a single commercial or selected line.
- Any future intervention or breeding trial requires a separate protocol, permits, power analysis and independent review.

## Data intake ledger

`docs/research/varroa-evidence-ledger-v1.csv` records what the named studies establish, access limitations and what they do not establish. It is an evidence inventory, not a local data collection.

## References

- Gebremedhn et al. (2025), *Occurrence and allele frequencies of genetic variants associated with Varroa drone brood resistance (DBR) in African Apis mellifera subspecies*, Journal of Invertebrate Pathology 209:108276. https://doi.org/10.1016/j.jip.2025.108276
- Chong-Echavez & Baer (2026), *Varroa mite resistance in a hybrid honey bee population in Southern California*, Scientific Reports 16:10952. https://doi.org/10.1038/s41598-026-45759-9
- Reinhold & Traynor (2026), *Comparison of nonchemical, organic and synthetic Varroa destructor control strategies in honey bee colonies*. https://doi.org/10.1002/ps.71364
- Bryant & Mikheyev (2026), *Why rotation and mixture fail: treatment history and the declining acaricide efficacy in Varroa destructor*. https://doi.org/10.1002/ps.71341
- Mazur et al. (2026), *Varroa control strategies of different beekeeper groups and corresponding honey bee colony mortality in Central Europe*. https://doi.org/10.1016/j.jare.2026.06.003


## Evidence update — 17 December 2026

Two additional genomic results sharpen the protocol:

1. A multi-ancestry whole-genome association study involving more than 1,500 colonies found Varroa-resistance traits to be substantially heritable but polygenic. It identified many significant associations, with no single locus explaining a large share of trait variance. This supports evaluating genome-wide prediction and polygenic background rather than building a marker-only selection rule. DOI: https://doi.org/10.1111/mec.70038 (2025; online record indexed 2025).
2. Davoodi et al. (first published 23 July 2026) applied mixed linear models with a leave-one-chromosome-out (MLM-LOCO) relationship matrix to uncapping behaviour. The study used 22,000 tagged workers from ten queen families, but genotyped 91 and 128 workers in the two years. It reported three overlapping SNPs and nine overlapping genes across linear and logistic analyses. The small genotyped sample and controlled observation-hive design limit cross-population prediction; the result is a candidate-mechanism comparator, not a locally validated selection test. DOI: https://doi.org/10.1002/vms3.71101.

The phenotype ontology now explicitly separates **uncapping**, **removal of infested brood / VSH**, and **recapping**. Uncapping is an initial behaviour, not sufficient evidence that infested brood was removed. Recapping is a distinct behaviour and may not map consistently to colony-level mite reduction. The analysis plan adds genomic relationship matrices / relatedness control, leave-one-chromosome-out sensitivity when genome-wide data support it, and an explicit comparison of single-marker vs polygenic prediction. Independent apiary and later-season holdouts remain mandatory.
