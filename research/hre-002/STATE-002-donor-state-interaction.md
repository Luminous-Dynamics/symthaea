# STATE-002 — Donor-aware genotype-by-cell-state inference

**Status:** preregistration draft; HRE synthetic pilots are not a CASTIE/SAIGE-QTL/jaxQTL reproduction  
**Parent:** [HRE-002 #14458](https://github.com/Luminous-Dynamics/symthaea/issues/14458)

## Research question

Can a method estimate genotype-by-state effects with calibrated type-I error and useful power when cells are nested within donors, cell counts are unequal, counts are sparse/overdispersed, and cell state is itself uncertain?

## Statistical unit

The independent sampling unit is the **donor**, not the cell. Cells are repeated observations nested within donor. Genotype is donor-level. Primary inference must account for donor dependence and relatedness where data require it.

## Required methods

- SAIGE-QTL: Poisson mixed-model single-cell count baseline.
- jaxQTL: count-based pseudobulk negative-binomial / Poisson baseline.
- CASTIE: genotype-by-context interaction model; pin exact version. The TenK10K paper uses CASTIE within SAIGE-QTL v0.2.5.1.
- TensorQTL interaction / CellRegMap or GLMM baselines where exact published protocols can be reproduced.
- Naive cell-independent regression only as an adversarial negative-control baseline, never as a valid donor-aware comparator.

## Simulation families

1. exact null: no genotype main effect and no interaction;
2. main-effect-only: constant genotype effect across state;
3. interaction-only: state-dependent genotype effect with no global main effect;
4. main plus interaction;
5. random donor intercepts and donor-specific state slopes;
6. uneven cells per donor and cell-type rarity;
7. count overdispersion, zero inflation or sparse expression where justified by the observed data-generating process;
8. noisy or misordered pseudotime / latent-state estimates;
9. batch and assay shifts;
10. cohort and allele-frequency shifts;
11. relatedness / population structure;
12. sample selection and missing-not-at-random cell capture.

## Analysis arms

Use a matched analysis frame and preserve each method's required inputs. Report results on:
- a realistic parameterisation from a named public dataset;
- controlled simulation families with known truth;
- negative controls and permutation checks;
- external cohort replication.

Do not claim an implementation reproduces SAIGE-QTL, jaxQTL or CASTIE until the exact published version, preprocessing, fixed/random effects, covariates, offsets, test statistic, null fitting and multiple-testing procedure have been matched.

## Metrics

Primary:
- type-I error at prespecified alpha;
- FDR and empirical power;
- bias and RMSE of interaction effect;
- interval coverage and width;
- calibration by expression abundance, cell abundance, donor count and context;
- performance in the least abundant cell contexts;
- replication rate and direction concordance in independent cohorts.

Operational:
- wall time, peak memory, accelerators and software versions;
- cells per donor distribution;
- donor count and minor allele count;
- missing/filtered donor and cell fractions.

Power and type-I error are paired criteria. A method that controls false positives only by destroying power does not qualify as a superior method.

## State-estimation uncertainty

Do not treat pseudotime as error-free. Where possible:
- estimate state uncertainty or posterior distributions;
- repeat association over plausible state orderings;
- compare continuous latent-state analysis to preregistered state bins;
- measure whether uncertainty attenuates or spuriously creates genotype-by-state effects;
- abstain where state identifiability is inadequate.

## Dataset version controls

TenK10K's data card records a 2026-06-27 correction to caQTL/eQTL colocalisation files due to allele-flipping issues and a 2026-11-16 update to state-interaction outputs using a CASTIE version intended to reduce false positives in the presence of main effects. Pin the corrected files and source revision; previous files are not interchangeable.

## Claim boundary

A statistically significant genotype-by-state interaction is a context-dependent molecular association. It does not by itself establish a causal regulatory mechanism, tissue benefit, clinical outcome or intervention target.
