# SA-MAC-REPRO-001 — Limpopo macadamia pollination and biocontrol reproduction

**Version:** 1.0.0  
**Status:** source metadata and protocol captured; raw inputs not acquired; no reanalysis claimed  
**Owner:** `symthaea-ecology` research programme  
**Tracking issue:** #14503

## Objective

Reproduce the two published South African macadamia studies from their original datasets and author code, then run explicitly separated sensitivity analyses. The work distinguishes pollinator visitation, pollination treatment, nut-set outcomes, arthropod functional groups, bat activity and pest damage. It does not compress these into one ecosystem-service score.

## Source inventory and acquisition status

### Dataset A — Smart orchard design improves crop pollination

Dryad DOI: `10.5061/dryad.c866t1gb6`  
Published on Dryad: 5 October 2023  
Collection period: July 2019–2020  
Location: ten macadamia orchards near Louis Trichardt/Makhado, Limpopo, South Africa  
License in README: CC0 1.0 Universal.

The published record exposes five files, total listed size 498.37 KB:

| File | Listed size | Contents documented by README |
|---|---:|---|
| `bush_alt_hive_temp_irrigation_var.csv` | 1.22 KB | Ten-farm/site environmental and management covariates; paired farms by altitude; hive density, semi-natural habitat, irrigation, varieties, age and row orientation. |
| `initial_final_nut_set_2020.csv` | 430.08 KB | 2,608 raceme records, 34 variables; initial/final nut set, tree/raceme identity, open/hand/exclusion pollination, predator exclusion, edge/inside position, landscape and management covariates. |
| `pollinator_observations_2019.csv` | 26.42 KB | 331 observation records, 14 variables; species counts during fixed five-minute observations, tree, date/time slot, observer, weather and observed racemes. |
| `README.md` | 9.70 KB | Data dictionary, provenance, treatment and file relationships. |
| `Temperatures_all_sites_July_Sept2019.csv` | 30.93 KB | 592 temperature records across study sites; source values for derived temperature summaries. |

The Dryad landing page currently says users must be logged in to download these individual files. The file-stream links were resolved, but direct download from this execution environment failed. No raw file bytes or checksums were obtained.

Related author analysis-code record: Zenodo DOI `10.5281/zenodo.8406104`. Pin the exact record version and package before attempting reproduction.

### Dataset B — Complementary effects of pollination and biocontrol services

Dryad DOI: `10.5061/dryad.5dv41nsc6`  
Published on Dryad: 16 August 2024  
Collection period: July 2019–May 2020  
Location: ten macadamia farms in Limpopo, South Africa  
License in README: CC0 1.0 Universal.

The rendered Dryad page displays two file panels bearing the same publication date: one with aggregate size 407.40 KB and a second [Input] panel with aggregate size 396.31 KB. The page view does not expose unambiguous version IDs for those panels. Do not infer version ordering from display order alone. The current [Input] panel lists:

| File | Listed size | File-stream ID | Contents documented by README |
|---|---:|---:|---|
| `bat_calls.csv` | 31.65 KB | 4473966 | 1,139 records of bat calls per recording round, species abbreviation, recorder, date/round and site. |
| `bat_species_abbrev.csv` | 1.92 KB | 4473967 | 40 species-abbreviation / family / guild mappings. |
| `bpc_pol_nut_sets_treatments.csv` | 8.04 KB | 4473968 | 40 treatment-level rows, 37 variables; biological-pest-control cage treatment, pollination treatment, tree position, farm pair, row orientation, tree, initial/final nut set and quality variables. |
| `Environmental_data.csv` | 609 B | 4473969 | Ten-farm/site covariates, including altitude, habitat, hive density, temperature and orchard management/design. |
| `insect_data.csv` | 94.16 KB | 4473971 | 1,804 arthropod-observation records, 15 variables; species/taxon, abundance, month, farm, tree, weather, temperature and functional group. |
| `nut_sets_full.csv` | 178.99 KB | 4473970 | 2,142 tree/raceme outcome records, 16 variables; pollination treatment (open, hand, exclusion), BPC exclusion/open control, tree position, farm and landscape covariates. |
| `README.md` | 22.13 KB | 4473997 | Data dictionary, original scripts, outcome definitions and file relationships. |
| `results.zip` | 58.81 KB | 4473965 | Original model summaries, model sets and result tables; use as a comparison target, not as raw observations. |

The first displayed panel shows differing sizes for some files (for example, `bat_calls.csv` 31.42 KB, `insect_data.csv` 94.19 KB and README 33.41 KB). The exact record/version metadata must be pinned before selecting either panel as the authoritative reproduction input. The current [Input] file stream IDs above are an inventory aid, not a verified checksum-backed archive.

Related author analysis-code record: Zenodo DOI `10.5281/zenodo.8382838`. The Dryad README documents five ordered R scripts using `glmmTMB` and `MuMIn` model-selection workflows, plus a results archive. Obtain the exact software release and environment rather than rewriting the analyses from the abstract.

## Published results to reproduce (not results of this work)

The 2023 article abstract reports, relative to pollinator exclusion, insect pollination increases of 304% in initial nut set and 23% in final nut set; hand pollination further improved nut set. It also reports relationships involving semi-natural habitat, row orientation and orchard edge/centre position.

The 2024 dataset abstract reports insect-pollination increases of 280% in initial nut set and 525% in final nut set, and approximately 40% lower insect damage with bat/bird biocontrol. These are published abstract estimates, not independent reanalysis results. The study README describes pollinator exclusion, hand pollination, bat/bird exclusion cages, tree position, insect functional groups and bat-call observations.

## Cross-dataset dependence and overlap risk

The two Dryad records must be treated as **potentially overlapping evidence**, not two independent replications, until a record-level crosswalk proves otherwise.

- The 2023 Dryad record describes ten South African macadamia orchards, collected in July 2019–2020 in Louis Trichardt, Limpopo. Its package includes 2,608 raceme-level nut-set records and 331 five-minute pollinator-observation records.
- The 2024 Dryad record describes ten macadamia farms in Limpopo over July 2019–May 2020. Its package includes 2,142 nut-set records, 1,804 arthropod observations and 1,139 bat-call records.
- The records share authors, geography, crop system, farm count and overlapping collection periods. Public landing-page metadata does not establish whether every farm, tree, treatment unit or raceme is identical across packages.

Before pooling any rows, estimating combined effects or presenting one dataset as external validation of the other:

1. Crosswalk farm/site IDs, tree IDs, raceme IDs, dates, treatment assignments and study-unit definitions.
2. Determine whether the 2,142 nut-set records are a subset, cleaned release, different treatment cohort or distinct measurement table relative to the 2,608 raceme records.
3. Identify duplicated, derived and repeated observations; preserve each record's source DOI, version and provenance.
4. Report the number of unique farms and treatment-assignment units, not the sum of row counts.
5. Until overlap is resolved, analyze each package separately and describe them as linked studies within one research programme. Any combined analysis must model shared farm/tree clusters and show a sensitivity analysis that treats the packages as dependent.

The 2023 page states ten orchards and a July 2019–2020 collection period; the 2024 page describes ten Limpopo farms and a July 2019–May 2020 period. The 2024 record also exposes two file panels bearing the same publication date, so the exact data version must remain pinned before acquisition. See the linked Dryad records in References.

## Analysis units and statistical safeguards

The principal sampling hierarchy is farm/site → tree → raceme / repeated observation. There are ten farms, paired according to altitude. Thousands of raceme or arthropod rows do **not** create thousands of independent orchard-level replicates.

1. Reproduce the authors' exact analysis scripts first, with original package versions, model formulae, filtering and transformations pinned.
2. Preserve farm/site and altitude-pair structure. Report the effective number of farm-level units prominently. Tree- and raceme-level treatment contrasts must retain their nesting / repeated-measures structure.
3. Do not claim landscape effects are supported by (n=2{,}608) independent sites because those rows are nested within ten farms.
4. For sensitivity, compare the original mixed model with a limited, preregistered set of alternatives: farm-level influence diagnostics, leave-one-farm-out sensitivity, and an explicit farm-cluster uncertainty analysis. With only ten farms, label these as sensitivity analyses; do not present unstable cluster-robust asymptotics as definitive.
5. Retain all original missingness codes (`NA`), treatment labels, units and exclusions. Do not impute unobserved pollen transfer, species identity, or missing outcome values without an explicitly justified model.
6. Report effect estimates and uncertainty for initial nut set, final nut set, nut quality / insect damage, insect abundance / functional groups and bat activity separately.

## Biological interpretation boundaries

- A five-minute flower-visitor observation records visitation during that window. It does not independently establish pollen deposition, compatible pollen transfer, fertilization or crop-level pollination efficacy.
- Experimental pollinator exclusion and supplemental hand-pollination treatments can support stronger inference about pollination limitation than visitation counts alone, but their treatment units and nesting must be preserved.
- Bat/bird exclusion cages are a distinct biological-control contrast. Insect damage outcomes are not pollination outcomes.
- Arthropod functional groups in `insect_data.csv` should remain pest / pollinator / predator / other labels from the source. Do not assume every taxon within a group has identical ecological effects.
- Bat-call counts are acoustic activity indices, not direct counts of predation events. Link them to damage outcomes only through the declared original design and model.
- Keep pollination and biocontrol treatment factors separate; estimate interaction/complementarity only where the original treatment structure supports it. Do not double-count service outcomes.

## Reproduction workflow and gates

### Gate 0 — immutable intake

- Resolve exact Dryad dataset version IDs and Zenodo record versions.
- Download each archive without modifying it.
- Save the original README and license text.
- Record source DOI, version ID, filename, byte size, SHA-256, retrieval timestamp and exact download URL.
- Retain a read-only raw/ directory; derived files belong elsewhere.
- The CSV manifest in `sa-mac-data-manifest-v1.csv` deliberately leaves checksums blank until actual bytes are acquired.

### Gate 1 — original reproduction

- Reproduce scripts in their stated order; capture R version and package lock.
- Compare model summaries, selected models, coefficients, uncertainty and effect-size tables with the archived `results.zip` outputs.
- Report exact match, numerical tolerance or discrepancy per endpoint. Do not silently update old scripts to current package defaults.
- Keep all transformations scripted and hash-addressed.

### Gate 2 — sensitivity and falsification

- Leave-one-farm-out influence analysis.
- Evaluate whether altitude-pair and farm clustering materially alter uncertainty.
- Compare original multimodel selection conclusions with a small, preregistered model set; disclose model-selection uncertainty.
- Test whether orchard-edge position and row orientation are confounded with habitat cover / altitude in these ten sites.
- Separate initial nut set from final retention; do not conflate pollination limitation with later survival or quality.
- Treat bat activity, arthropod abundance and insect-damage variables as distinct measurements.

### Gate 3 — independent reproduction

An independent reviewer must be able to retrieve the pinned raw archives, verify checksums, recreate the analysis environment, run the scripts from a clean directory and regenerate the reported tables without network access after acquisition.

### Acceptance targets (targets, not achieved results)

- 100% of raw files are enumerated, version-pinned and SHA-256 verified.
- 100% of author scripts run in a pinned environment or each failure is documented and isolated.
- Every reported estimate has a reproducible formula, sample size, unit, uncertainty interval and farm/tree/raceme level.
- No treatment or covariate is silently dropped.
- Every orchard-level inference discloses the ten-farm sample limitation.
- Visitation, pollination treatment, nut set, biocontrol and pest damage remain separate constructs.
- Independent clean-room reproduction regenerates author results within predeclared tolerances.

## Current blockers and non-claims

- Raw Dryad downloads did not succeed in this environment. The 2023 page explicitly displays a login requirement for file downloads; direct 2024 file-stream links also failed from the present runtime.
- No data rows were downloaded, hashed or analyzed.
- No R environment or package set was executed.
- No author result has been independently reproduced.
- No current South African ecological-status claim or new intervention effect is inferred from 2019–2020 observations.

## References

- Anders et al. (2023), *Smart orchard design improves crop pollination*, Journal of Applied Ecology 60:624–637, DOI: https://doi.org/10.1111/1365-2664.14363
- Dryad data for the 2023 study: https://doi.org/10.5061/dryad.c866t1gb6
- Author analysis code for the 2023 study: https://doi.org/10.5281/zenodo.8406104
- Anders et al. (2024), *Complementary effects of pollination and biocontrol services enable ecological intensification in macadamia orchards*, Ecological Applications 34(8):e3049, DOI: https://doi.org/10.1002/eap.3049
- Dryad data for the 2024 study: https://doi.org/10.5061/dryad.5dv41nsc6
- Author analysis code for the 2024 study: https://doi.org/10.5281/zenodo.8382838
