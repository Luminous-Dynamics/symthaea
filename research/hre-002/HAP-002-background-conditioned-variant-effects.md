# HAP-002 — Background-conditioned, phased variant effects

**Status:** preregistration draft; no empirical HRE run  
**Parent:** [HRE-002 #14458](https://github.com/Luminous-Dynamics/symthaea/issues/14458)

## Research question

For the same variant, does the predicted and experimentally measured molecular effect change across naturally occurring phased local haplotypes? If observed differences exist, can the analysis distinguish true effect modification from linkage-disequilibrium tagging, cohort composition, phase uncertainty and assay-power differences?

## Estimand

For variant (v), background (h), molecular context (c) and assay (a), define:

`Delta(v,h,c,a) = Y(v_{alt},h,c,a) - Y(v_{ref},h,c,a)`.

The target is the **within-background counterfactual contrast** between alternate and reference allele under the same remaining haplotype/context, not a raw between-population association.

This contrast is not directly observed for a single person. It must be estimated using suitable experimental evidence, validated molecular models, or statistically justified natural-variation designs. Predicted contrasts and measured contrasts must remain separate.

## Competing explanations

1. Cis haplotype modifier or local sequence interaction changes the actual variant effect.
2. Trans background or cell-state modifier changes the effect.
3. A marker tags the true causal variant differently due to LD.
4. Cohort composition, ancestry-associated allele frequency, batch or assay coverage creates apparent heterogeneity.
5. Phasing error, missing structural variation, reference-build mismatch or variant-normalisation error creates a false contrast.
6. Evidence is insufficient to identify which explanation applies.

## Methods / baselines

Required where inputs and terms permit:
- single-reference sequence baseline (AlphaGenome 1);
- AlphaGenome 2 as a separate Preview profile, with dynamic cell-state conditioning;
- pVEP reproduction/profile where its code, dependencies and training/variant assets are available;
- hEVO v2 reproduction only after code, checkpoint, data rights and non-commercial/no-derivatives restrictions are resolved;
- dosage-only linear model;
- phase-aware local haplotype model;
- phase-aware model with an explicit interaction term;
- LD-aware association baseline and causal-variant-conditioned diagnostic.

Do not call these a matched comparison unless inputs, variant set, reference build, biological assay, sequence context and compute budget are actually matched.

## Mandatory split design

Primary tests must include:
- **individual-held-out:** all samples/cells from an individual occur in one partition;
- **cohort-held-out:** no individuals, related samples or derived records leak between cohorts;
- **locus/haplotype-block-held-out:** linked variants and overlapping local sequence windows stay together;
- **variant-family-held-out:** related alleles / equivalent representation not split across train and test;
- **assay-held-out:** training and test assay batches or platforms are distinct where feasible.

Record the relationship between cohorts. Different cohort names do not prove sample independence. Use immutable sample-level pseudonymous manifests under applicable data governance; never commit individual-level genomic data to this repository.

## Required negative and positive controls

- constant causal effect with cohort-specific LD at a tag marker;
- true interaction-only effect with no detectable main effect;
- main-effect-only signal with no interaction;
- cis modifier and trans modifier kept distinct;
- no interaction (negative control);
- phase-switch / phase-permutation control;
- unresolved phase must trigger a separate uncertain/abstain path, not guessed phase;
- allele flip and strand-orientation control;
- genome-build mismatch and left-normalisation failure controls;
- ancestry/cohort composition shift with unchanged causal effect;
- assay power and coverage imbalance.

## Metrics

Report independently:
- within-locus Spearman/Pearson correlation against measured effects;
- direction accuracy with uncertainty interval;
- effect-size bias and RMSE;
- effect-heterogeneity detection FDR and power;
- prediction interval coverage and interval width;
- Brier/log score only for explicitly probabilistic targets with calibrated labels;
- PR-AUC for rare positive labels, alongside prevalence and precision at fixed recall;
- worst-context and cohort-stratified performance;
- selective risk versus coverage, including abstentions;
- compute, memory and inference cost.

Do not use a single weighted score. A large win on a common easy variant class cannot compensate for a severe rare-variant, cohort or calibration failure.

## Data intake

Candidates:
- HPRC phased assembly resources: pin an actual released version and sample consent/usage constraints. The official timeline currently lists Release 2 as Spring 2025 and describes Release 3 as a Summer 2026 target; do not claim Release 3 is released until a specific release page and artifacts confirm it.
- 1000 Genomes / IGSR / HGDP haplotype resources used in pVEP: verify exact files, licences and sample overlaps.
- GTEx eQTL / sQTL and TenK10K public summary outputs: pin version and allele harmonisation. TenK10K's 2026-11-16 state-interaction update must be used for those outputs.
- MPRA, MAVE, CRISPRi and other functional evidence: keep assay endpoint and design explicit; do not pool incompatible modalities without a validated measurement model.

## Safety and claim boundary

This is a research benchmark, not a clinical variant interpretation tool. A variant score is not a measure of a person's worth, reproductive fitness, intelligence, or health destiny. No embryo-selection, reproductive ranking, or genome-editing recommendation may be emitted from this benchmark.
