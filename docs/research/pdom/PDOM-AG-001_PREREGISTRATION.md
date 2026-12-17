# PDOM-AG-001 — preregistration template for PAW biological response

**Version:** 0.4 draft. Research planning only; no equipment, agricultural deployment, food/feed or field-release authorization.

## Decision question

For **[crop species]**, **[cultivar]**, **[commercial seed source/lot]**, and baseline **[vigor/moisture/storage/pretreatment]**, does a chemistry-defined plasma-activated-water exposure delivered by **[application method]** improve **[one prespecified biological outcome]** versus water and matched chemical/nutrient controls, without adverse effects on the predeclared outcomes?

Do not frame the study as “X minutes of plasma improves growth.” Nominal generation time is a process descriptor; biological exposure must be tied to measured liquid chemistry at application.

## Biological baseline (B)

Record species, cultivar, supplier, seed lot, harvest/year if known, seed age, pretreatment/priming/coating, baseline viability/germination, moisture, seed age/storage temperature/humidity/light, stratification/dormancy, seed mass/size distribution, developmental stage and soil/substrate context. Use commercially traceable seed lots where possible. Do not select a low-vigor lot after seeing outcomes.

## Exposure characterization (C/K/A)

**C — chemistry:** For starting water and each independent PAW batch, record matrix and validated species-specific measurements. Consider pH, conductivity, temperature, ORP (nonspecific aggregate diagnostic only), hydrogen peroxide, nitrite, nitrate, dissolved ozone where relevant and additional species justified by process chemistry. Record assay/method revision, calibration, blanks, matrix recovery, precision, LOD/LOQ, uncertainty and sampling time. Do not convert below-LOQ values to exact zero.

**K — kinetics/storage:** Measure at generation and application. Freeze vessel material, headspace, closure, temperature, light, mixing, interval and aging sampling schedule. Record the exact interval for each batch. A single initial measurement does not establish storage stability.

**A — accessibility/delivery:** Record application geometry/method (soak, priming, irrigation or other), liquid volume per seed/seed mass, seed:liquid ratio, contact time, temperature, mixing, drainage/rinse, drying and time to sowing. A beaker concentration is not intracellular dose. Do not claim uptake without appropriate measurement or mass balance.

C/K/A/B is a multidimensional exposure/context descriptor, not a universal scalar or direct measurement of intracellular state.

## Minimum experimental arms

1. **Water control:** same source matrix, handling, storage and delivery.
2. **PAW:** one or more chemistry-defined exposure levels with independent preparation batches.
3. **Matched chemical control:** synthetic mixture reproducing relevant measured stable species and pH/ionic conditions as closely as feasible, analytically verified. Identify transient species it cannot reproduce.
4. **Nutrient control:** when nitrate/nitrite or other nutrients could explain the response, include an equal-nutrient control matched to delivered amount. Consider isotope tracing (e.g. 15N) only when nitrogen-source attribution is central and analytical capability exists.

Optional mechanistic arms may isolate pH, nitrate, nitrite, peroxide or combinations. Predeclare confirmatory versus exploratory arms. Matched controls matter because PAW may change acidity, nutrient load and redox chemistry simultaneously.

## Independent units, randomization and blinding

An independently prepared PAW batch is a process-level cluster. Many seeds from one preparation do not create many independent PAW preparations. Use multiple independent batches and randomized seed subsamples across biological trays/plates. Block by seed lot, day, chamber shelf or other nuisance factors; randomize position and measurement order; blind endpoint assessors where feasible.

State the true independent unit and cluster structure. Avoid pseudoreplication with binomial/beta-binomial or mixed-effects methods as justified.

## Two-stage design

**Feasibility stage:** confirm chemistry assays, recovery, aging, delivery repeatability, baseline germination, assay range and cluster variance. Use it to size the confirmatory study; do not claim confirmatory efficacy from exploratory results.

**Confirmatory stage:** freeze chemistry windows, independent PAW batch count, biological clusters, seed criteria, endpoint, practical margin, sample size, timepoints, statistical model, multiplicity, missing-data and exclusion rules. Archive preregistration and analysis hash before unblinding.

## Outcomes

Choose one primary endpoint based on the agricultural decision: germination proportion by a defined time/radicle criterion; time-to-germination; validated seedling vigor; or biomass/nutrient uptake/yield at a development stage with adequate design.

Secondary endpoints may include germination-time distribution, abnormal seedlings, root/shoot length, survival, biomass, chlorophyll, nutrient uptake, soil chemistry and microbiome sentinels. Measure harms and null outcomes. Petri-dish germination does not establish field yield.

## Sample size and analysis

No universal seed count applies. Use pilot estimates of baseline proportion/variance, within-tray and between-batch correlation, attrition and minimum practically important effect. Calculate at the correct independent/cluster level and account for multiple doses/confirmatory contrasts.

A statistician should finalize:
- Germination proportion: binomial GLMM or beta-binomial model with treatment fixed and PAW batch/tray/seed-lot clusters represented appropriately.
- Time to germination: survival/interval-censored model with scoring interval fixed in advance.
- Continuous vigor/biomass: mixed model with block/batch/lot structure.
- Report absolute and relative effects, confidence intervals, batch-level heterogeneity, full dose results, missingness and deviations.
- Do not treat seeds within one tray or one PAW batch as independent process replicates.

## Hard gates and transfer

Predeclare adverse-effect limits for abnormal seedlings, growth penalties, soil pH/salinity, microbiome sentinels, nutrient leaching or residues. No recommendation follows from germination alone.

After lab and greenhouse repeatability, challenge transfer using an external seed lot/cultivar and independent site. Field plots require randomized blocks and plot-level analysis where appropriate; record soil, weather, irrigation and management. Hold out one site or season prospectively. No universal crop-growth claim from one cultivar, batch or laboratory.

## Evidence bundle and decision

Link water source, PAW batch/passport, chemistry and raw assay files, storage/application timeline, seed supplier/lot/baseline and storage, delivered volume, randomization map, tray/plot genealogy, raw images/observations, analysis code/hash, preregistration, deviations, exclusions and waste records.

Predeclare superiority, non-inferiority or feasibility. Require the practical/statistical rule and all safety/stewardship gates. If data are insufficient or outside the transfer envelope, abstain rather than extrapolate.
