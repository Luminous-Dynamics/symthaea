# PDOM v0.4 — from plasma settings to qualified process networks

**Date:** 17 December 2026  
**Status:** research and engineering execution plan; no physical qualification claimed.

## Thesis

The finished engineering object should not be a reactor, recipe or dashboard. It should be a **qualified process envelope**: a versioned, evidence-linked relationship between equipment state, delivered exposure, target/matrix state, downstream outcome, integrity/safety limits and transfer conditions.

PDOM should be an interoperable evidence and qualification layer over plasma and complementary unit operations—not a replacement for vendor controllers, QMS, process historians, test-method standards, or statistical authorities.

## Paradigm shifts

1. **Settings → observed delivered state.** Nominal voltage, exposure time, gas flow and nominal power are process inputs, not delivered dose. Bind calibrated telemetry, target geometry, treatment path, material/liquid state, environmental context and measurement uncertainty. For PAW, measure species-resolved chemistry at generation and application time; ORP is not species-specific dosimetry.
2. **Scalar dose → typed exposure.** Direct CAP and PAW are different exposure modes. For PAW biology preserve C/K/A/B: C = species-resolved chemistry; K = concentration-time trajectory, aging and storage; A = accessibility, contact geometry and target-normalized delivery; B = organism/cultivar/lot/developmental baseline. This is a multidimensional exposure/context descriptor, not a universal scalar or direct intracellular measurement.
3. **Single treatment → complementary process train.** Plasma may be one stage among electrochemical oxidation, adsorption, membranes, catalytic polishing, washing, drying or post-cure. Each stage must declare its input/output state and residual streams. Never add standalone removal percentages to infer chain performance.
4. **Parent disappearance → chemical and toxicological closure.** For PFAS keep parent analyte, transformation products, fluoride release, total organic/total fluorine inventory, mass-balance closure and residual toxicity as separate endpoints.
5. **Maximum response → constrained useful outcome.** Optimize downstream efficacy, integrity, safety, energy, consumables, water, waste, throughput, maintenance and lifecycle cost. Safety and integrity gates are non-compensatory.
6. **Passing recipe → bounded transfer envelope.** Qualification attaches to material/grade/supplier/lot, matrix, reactor/head/electrode, gas, calibration, recipe, environment, endpoint method and site conditions. Unknown applicability means abstain.
7. **Random-row ML → prospective transfer.** Hold out entire papers, labs, reactors, suppliers, material families, cultivars, seed lots and time periods. Report calibration, worst-group error, selective risk, OOD detection and abstention.
8. **Information gain → decision value.** Rank experiments by expected reduction in decision regret or false-safe risk per total cost, against random, space-filling, uncertainty-only and small-oracle baselines.

## Industry comparison

| Capability | Existing industrial baseline | PDOM opportunity |
|---|---|---|
| Generator/process control | Vendor systems already monitor process variables, stability, recipes, alarms and traces. | Ingest vendor receipts; do not rebuild the controller. |
| Inline QA | Monitored process values can detect drift; downstream property may be tested separately. | Bind treatment records to independent downstream outcome and specimen lineage. |
| Surface treatment | Wetting/contact angle and surface diagnostics are common; aging and substrate damage remain relevant. | Qualify aged bond/coating performance plus surface integrity. |
| PAW/agriculture | Literature reports variable outcomes and heterogeneous exposure definitions. | Application-time chemistry, matched controls, independent PAW batches and crop/lot transfer. |
| PFAS/water | Parent removal and defluorination can diverge across processes. | Whole-train fluorine balance, byproducts, toxicity and energy accounting. |
| Evidence portability | Vendor histories are often ecosystem-specific. | Vendor-neutral passport and independently verified cross-site evidence. |

Plasmatreat’s published PCU description already includes monitoring of process gas flow, power, pressure and plasma stability, recipe storage and traceability. A dashboard-only product is therefore not adequate differentiation. The proposed edge is downstream evidence, transfer calibration and lifecycle-scoped qualification.

## Benchmark ladder

### A — software/evidence correctness
- 100% exact disposition on frozen known-answer fixtures.
- Zero qualified/PASS results when critical identity, calibration, exposure, endpoint, denominator, lineage, cluster or byproduct evidence is missing.
- 100% detection of registered identity substitution, state-handoff mismatch, cycles, missing dependencies and digest changes.
- Zero promotion of parent PFAS loss to defluorination, mineralization or toxicity reduction.
- Deterministic replay; exact input/schema/evaluator/test/fixture digests in each receipt.

### B — measurement-system capability
Document method validation, calibration traceability, recovery, blanks, duplicates, LOD/LOQ, matrix effects and uncertainty for each critical measurand. Estimate repeatability/reproducibility across days, operators, instruments and labs. Measurement uncertainty must be small enough to resolve the predeclared practical-effect margin.

### C — pilot feasibility
Demonstrate qualified and stable process operation; estimate variance, cluster correlation, assay range, aging kinetics and failure modes. Select the endpoint and practical margin with the application owner. Calculate sample size from pilot variance and the correct independent-unit/cluster structure.

### D — confirmatory comparison
Preregister before confirmatory outcomes are accessed. Compare against untreated and strongest feasible incumbent under matched material/matrix, geometry, handling and resource budget. Report paired/cluster-aware effect, confidence interval, deviations, missingness and all prespecified outcomes. Use canonical CEB-STAT-001 for comparative claims.

### E — external transfer
Leave-one-lab/site/reactor/supplier/material-lot/cultivar-out tests and prospective chronological holdout. Report coverage, abstention, calibration, worst-group error/effect, OOD false-safe rate and transfer cost. No global qualification from one laboratory or lot.

### F — whole-life performance
Report energy per accepted part/treated area/volume/mass of fluorine defluorinated, water/consumables, throughput, yield/scrap, waste/byproduct route, maintenance, equipment life, requalification burden and total cost per accepted useful outcome.

## First executable pilots

### PDOM-SURF-001 — polymer surface preparation
Select one named substrate grade and one real adhesive/coating/printing application. Primary endpoint is application-relevant downstream bond/coating performance after service-relevant aging; contact angle is secondary. Surface integrity (barrier, mechanical, chemical and dimensional) is a hard constraint. Compare untreated, incumbent corona/flame/primer or other feasible baseline, and the candidate plasma process.

A 2026 LDPE/HDPE study observed improved wettability alongside increased water-vapour and oxygen permeability. This supports co-qualifying functional performance and substrate integrity rather than optimizing wetting alone.

### PDOM-AG-001 — PAW response and transfer
Select one species, cultivar, commercial seed source and seed lot. Choose one primary biological endpoint with an agronomist. Measure chemistry at generation and application; include water, species/pH-matched chemistry and nutrient-matched controls where relevant. Treat independent PAW batches and trays/plots as clusters. Lab and greenhouse windows precede field testing.

A 2026 meta-analysis of 164 PAW studies reported high heterogeneity; the pooled germination-percentage estimate crossed zero. Do not make universal growth claims.

## Specialist PFAS extension

Execute only with a qualified environmental analytical laboratory and controlled waste pathway. Reproduce the published PFOA plasma–BDD tandem case first. Include plasma-only, BDD-only, tandem and untreated controls. Measure full PFAS profiles, transformation products, fluoride, total fluorine in relevant phases, mass balance, residual toxicity, electrode condition and whole-train energy. No potable-water or household claim.

## Twelve-week dependency sequence (not a completion promise)

1. Lock one application, partner and decision owner.
2. Lock methods, calibration, uncertainty, data rights and raw-data custody.
3. Run feasibility to estimate variability, cluster structure and aging.
4. Freeze confirmatory protocol, practical margin, sample size, comparator and exclusions.
5. Run randomized confirmatory study with blinded endpoint assessment.
6. Independently replay the analysis.
7. Challenge transfer with one prespecified site, lot, supplier or reactor change.

## Architecture additions

Add a study-record object that references—not duplicates—the v0.3 Plasma Process Passport, MFG-PROC-000, CEB-STAT-001, CEB-LEAK-001, metrology, methods, evidence DAG, material and lifecycle authorities. Record preregistration/version/hash, independent unit, clusters, raw-data lineage, missingness/exclusions, analysis executable/version and claim scope.

## Falsifiable success definition

PDOM succeeds only when it can refuse unsupported claims, reproduce a valid claim from immutable evidence, quantify applicability boundaries, detect changes that invalidate those boundaries, and demonstrate improvement over the strongest feasible incumbent on the user's real endpoint and whole-life constraints.
