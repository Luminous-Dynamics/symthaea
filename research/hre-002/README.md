# HRE-002 — Background-conditioned, phased and cell-state-aware variant effects

**Status:** Research protocol / preregistration draft  
**Date:** 2026-12-16  
**Issue:** [#14458](https://github.com/Luminous-Dynamics/symthaea/issues/14458)  
**Claim ceiling:** No biological performance, clinical utility, or genome-enhancement claim is established by this specification.

## Mission

Build an independently reproducible evaluation for variant-effect methods that conditions on the **actual phased local haplotype and biological context**, then tests whether predicted molecular effects are supported by independent functional evidence.

The target is not a "best human genome". The target is a more accurate and better-calibrated description of how naturally occurring genetic variation behaves in distinct biological contexts, while preserving diversity and individual autonomy.

## Paradigm shift

Replace a single context-free score:

`variant -> score`

with a conditional effect surface:

`variant × haplotype × local background × cell identity × cell state × assay`.

A difference between backgrounds must be decomposed into at least four explanations:

1. **True effect modification:** the same causal allele has a different effect in the presence of a measured modifier or regulatory state.
2. **LD/tagging difference:** the measured marker tags a causal variant differently across cohorts.
3. **Measurement/power difference:** cell count, assay sensitivity, state-estimation error or sample size changes what can be detected.
4. **Unresolved mechanism:** available evidence cannot distinguish the explanations.

Do not treat ancestry labels as biological mechanisms. Analyse alleles, haplotypes, LD, measured covariates, cohort design and uncertainty directly; report group-stratified performance to detect portability failures, without essentialist or deterministic interpretations.

## Why this programme now

- The pVEP 2026 bioRxiv preprint applies background-conditioned predictions to thousands of human genomes and reports context-dependent predictions for approximately 85,000 missense, splice and UTR variants. This is a motivating preprint result, not a clinical validation. DOI: [10.64898/2026.04.04.715328](https://doi.org/10.64898/2026.04.04.715328).
- hEVO v2 (bioRxiv, 2026-12-08) reports a haplotype-pretrained model trained on 4.784 billion distinct haplotype sequences reconstructed from 63,809 people across eight cohorts and reports leading results in 18/19 primary comparisons. It remains a preprint; its paper is CC-BY-NC-ND 4.0. Code, checkpoint, training-data access and reproducibility are not assumed. DOI: [10.64898/2026.10.19.760276](https://doi.org/10.64898/2026.10.19.760276).
- AlphaGenome 1 provides a strong sequence-to-function baseline; its original paper reports 22/24 genome-track and 25/26 variant-effect task wins in its own evaluation. The authors state personal-genome prediction was not benchmarked. AlphaGenome 2 is a distinct condition-aware model with a 2026-11-17 bioRxiv preprint and a non-commercial research API announcement. Its authors report TenK10K single-cell eQTL causal-variant recall of 30% vs 16% at 90% precision and directional-effect recall of 43% vs 23% at 90% accuracy; these are preprint claims, not independent HRE reproductions. Keep versions separate.
- SAIGE-QTL, jaxQTL and CASTIE establish serious donor-aware count and genotype-by-context baselines. CASTIE must be tested as a method in its own right, not represented by a generic OLS interaction approximation.
- The TenK10K 2026 multiome work and its public data card record corrected colocalization files (2026-06-27) and updated state-interaction outputs using a newer CASTIE version (2026-11-16). Dataset and method versions must be pinned before intake.

## Scope

This research directory defines:
- competitive baseline ledger and artifact-rights audit;
- HAP-002: background-conditioned, phased variant-effect benchmark;
- STATE-002: donor-aware, cell-state interaction benchmark;
- STATE-003: expression-conditioned cross-modality transfer to unseen cell states;
- split/metric preregistration and synthetic counterexamples;
- an evidence-claim ladder separating prediction, association, perturbational causality, tissue function and organism-level outcome.

## Relationship to existing Symthaea code

- `symthaea-genomics` currently addresses degraded/ancient DNA assembly, damage modeling, quality assessment and repair. It is not repurposed as a clinical variant-effect predictor.
- `symthaea-population` contains population simulation and reproductive-strategy modules. This HRE protocol does not add human reproductive ranking, embryo selection or eugenic optimization to that crate.
- Use the existing `symthaea-evidence-plane` and epistemic types for run identity, measured evidence counters and integrity checks. Do not create a competing generic evidence API.
- This phase is documentation and benchmark-contract work under the repository's established `research/` structure. No new crate or dependency is required.

## Non-goals and safety boundary

- No clinical interpretation or medical decision support.
- No embryo selection, reproductive optimization, genetic ranking of people or population "fitness" scoring.
- No genome-editing instructions, wet-lab protocols or intervention designs.
- No inference that a model score demonstrates safety, benefit or heritability.
- No use of AlphaGenome outputs to train another model where its terms prohibit it.
- No adaptation or redistribution of hEVO materials beyond their stated CC-BY-NC-ND paper licence; code/checkpoint/data rights remain unverified.
- No access to controlled individual-level data in this documentation phase.

## First empirical path

1. Reproduce the public-data pVEP/HAP comparisons where code, variant tables and source licences permit.
2. Use version-pinned HPRC Release 2 / other accessible phased haplotypes as a representation audit; verify whether HPRC Release 3 has actually been published before claiming or using it.
3. Run matched AlphaGenome 1 and AlphaGenome 2 profiles separately, recording model version, context, output modality, API/model terms and query date.
4. Reproduce TenK10K/CASTIE only from corrected, immutable release files; use SAIGE-QTL and jaxQTL as statistical comparators.
5. Require independent assay or cohort evidence before any biological superiority statement.

## Acceptance gates

- Dataset, method, checkpoint, assay, genome build, variant normalization, licence and access are pinned.
- Splits are by individual, cohort, locus/haplotype block, variant family and assay as appropriate; random row splits are prohibited for primary claims.
- Main-effect-only, interaction-only, LD-tagging, phase-uncertain, low-power and null controls are present.
- All primary metrics are reported separately; no weighted scalar may hide a failure.
- Claim level is never promoted without the corresponding evidence class.
- Local JSON and deterministic fixtures validate; unavailable Rust toolchains, external data and CI remain explicitly pending.

## Reproducible synthetic fixture

The benchmark-design counterexamples are executable locally without biological data:

```bash
cd research/hre-002
python3 -m pip install -r requirements-synthetic.txt
python3 -m unittest discover -s tests -v
python3 scripts/synthetic_counterexamples.py --output reports/synthetic_counterexamples.v1.json
```

The synthetic runner uses NumPy only. Its confidence intervals use a large-df Cornish–Fisher approximation for the Student-t critical value; validate that approximation or replace it with an exact quantile implementation before publication-grade statistical inference.

## Executable phase-sensitive counterexample

The HAP-002C fixture demonstrates why two double-heterozygous individuals can have identical unphased dosage (1,1) but different cis/trans haplotypes, and how phase error attenuates any phase-dependent prediction. It includes a no-cis-effect negative control.

```bash
python3 -m unittest discover -s tests -v
python3 scripts/haplotype_phase_counterexample.py --replicates 200 --n 5000 --output reports/haplotype_phase_counterexample.v1.json
```

The fixture is synthetic only. It does not establish that any real variant pair has a cis-regulatory effect.

## Documents

- [Competitive baseline ledger](competitive_baselines.v1.json)
- [Benchmark manifest](benchmark_manifest.v1.json)
- [Evidence claim ladder](evidence_claim_ladder.v1.json)
- [HAP-002 protocol](HAP-002-background-conditioned-variant-effects.md)
- [STATE-002 protocol](STATE-002-donor-state-interaction.md)
- [STATE-003 protocol](STATE-003-expression-conditioned-unseen-state-transfer.md)
- [Access and rights audit](ARTIFACT_ACCESS_AUDIT.md)
- [Synthetic counterexamples](synthetic/README.md)
- [HAP-002C phase-sensitivity results](reports/haplotype_phase_counterexample.v1.json)
