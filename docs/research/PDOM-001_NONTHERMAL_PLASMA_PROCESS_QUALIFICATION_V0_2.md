# PDOM-001 — Non-thermal plasma process qualification

**Version:** 0.2  
**Date:** 2026-12-17  
**Status:** research design and software-contract proposal; no physical validation claimed.  
**Tracking issue:** https://github.com/Luminous-Dynamics/symthaea/issues/14522

## Executive thesis

Luminous should not compete by producing an undifferentiated plasma source or another generic monitoring dashboard. Industrial vendors already provide automated atmospheric-plasma equipment, process monitoring, gas/power controls, recipe storage and inline integration.

The defensible opportunity is to qualify the complete **process-to-outcome chain** across equipment, material or liquid matrix, delivered exposure, chemistry, application, downstream performance, aging, byproducts, maintenance and lifecycle.

The unit of comparison is a **qualified useful outcome**, not nominal generator power, treatment time, contact-angle reduction, parent-contaminant disappearance or microbial reduction in isolation.

## Scope boundaries

Included:
- atmospheric / low-temperature non-thermal plasma surface processing;
- plasma-activated water and other plasma-activated liquids;
- controlled seed and plant research;
- selected non-potable water and wastewater side-stream research;
- PFAS concentrate-then-destroy research in specialist laboratories;
- food-contact and produce-processing research in qualified food laboratories;
- contained air-treatment emissions research;
- process dosimetry, modelling, data quality, experiment selection and evidence qualification.

Excluded:
- fusion, tokamak, kinetic plasma solvers and high-temperature plasma;
- medical / therapeutic CAP claims;
- DIY high-voltage source or reactor construction instructions;
- domestic potable-water and occupied-room air-treatment product claims;
- food sterilization claims or unqualified food-process recipes;
- unsupervised robotic execution of plasma experiments.

## Paradigm shifts

### 1. Reactor settings → delivered dose

Voltage, nominal generator power and exposure time do not by themselves define dose.

For direct CAP, retain the multiphysics exposure: electrical input/coupled energy, discharge geometry, gas composition and flow, humidity, standoff, treated area, target temperature, spatial uniformity and relevant optical/electric-field diagnostics.

For PAW/PAL, the exposure is a time-dependent liquid chemical state: measured species, concentrations, chemistry at generation, storage/aging, delivery geometry, amount applied and chemistry at actual application time. Direct CAP and PAW/PAL must not share one generic dose field.

The 14 September 2026 reporting framework explicitly proposes process–chemistry–dose–bioresponse reporting and a minimum checklist. ORP is useful as a supporting measurement but is not a species-specific assay. DOI: https://doi.org/10.1002/ppap.70259

### 2. Maximum surface activation → constrained surface integrity

Contact-angle reduction and surface-energy increase are intermediate diagnostics, not product qualification. Optimize downstream adhesion, coating or printing outcomes together with barrier integrity, permeability, bulk strength, oxidation, appearance, aging and hydrophobic recovery. A more wettable surface may still be a worse product.

### 3. Parent-compound loss → complete transformation accounting

For PFAS and other persistent compounds, disappearance of a parent analyte is not proof of mineralization, defluorination or detoxification. Report parent species, transformation products, fluoride, total organic/total fluorine where applicable, aqueous/gas/solid/reactor residues, uncertainty, toxicity screens, concentration factor and full treatment-train energy as separate endpoints.

A June 2026 gas-dispersed CAP PFOS study reported up to 99.99% parent degradation but 35% defluorination and fluorine mass-balance recoveries spanning 31–106%. Complete mineralization was not established. DOI: https://doi.org/10.1038/s41598-026-57490-6

### 4. Positive laboratory response → transferable crop/material/matrix envelope

A 15 April 2026 meta-analysis included 164 PAW studies. The pooled germination-percentage estimate was not statistically significant; other pooled plant outcomes were heterogeneous. The correct next step is crop-, cultivar-, seed-lot-, soil- and dose-specific prospective testing, not universal growth claims. DOI: https://doi.org/10.3389/fpls.2026.1754073

A further review published in December 2026 frames plasma as a testable redox input and emphasizes chemistry-matched controls to distinguish reactive redox effects from nitrate nutrition, acidity and physical surface modification. https://www.sciencedirect.com/science/article/pii/S2667137926000639

### 5. Random-row ML → grouped and prospective validation

Literature observations from the same paper, laboratory, reactor or substrate family are correlated. Random-row splits are useful only for historical comparability. Require grouped paper/lab/reactor/material-family holdouts and a prospective frozen cohort. Report calibration, selective risk, worst-group error and out-of-domain abstention.

### 6. Information gain → decision value

Choose experiments according to expected reduction in decision regret, false-safe risk or qualification cost per rand/hour/sample/kWh. Compare with random, space-filling, uncertainty-only and exact small-instance oracle policies. Information gain is a diagnostic objective, not a substitute for decision value.

### 7. Static qualification → lifecycle passport with scoped invalidation

A process passport binds exact process, equipment, material/matrix, calibration, trace, exposure, endpoint methods, specimen/lot lineage, analysis, uncertainty, byproducts, safety, maintenance and claims. Material, reactor, recipe, calibration, method, software or environment changes trigger a dependency-scoped impact assessment; unrelated claims should not be invalidated.

## Industry comparison and differentiation

Plasmatreat documents process monitoring for plasma generation, gas flow, power, pressure and plasma stability, plus recorded process values and quality assurance. Surfx documents integration-ready atmospheric plasma, real-time monitoring, line integration and data logging. These capabilities mean generic monitoring, a recipe UI or an on/off alarm is not a differentiation claim.

References:
- https://www.plasmatreat.com/en/products-and-services/process-control
- https://www.surfxtechnologies.com/products/atomflo-int/

Luminous should compare matched incumbent routes using:
- process-window robustness across lots, heads, geometries and sites;
- treatment spatial uniformity and repeatability;
- downstream bond/coating/printing yield and aged performance;
- substrate-integrity penalties (barrier, permeability, strength, appearance);
- time and evidence cost to requalify after changes;
- energy, gas, consumables, takt time, scrap, maintenance and total cost per accepted article;
- independent transfer across reactor head, production line, site and material grade.

For PAW/agriculture compare with untreated water, chemistry-matched controls (e.g. pH/nitrate controls where relevant), and the strongest feasible conventional irrigation/seed-treatment comparator. For water treatment compare with relevant adsorption, UV, oxidation or separation processes under matched matrix and treatment endpoint. For food compare with established food-specific processes under specialist supervision. For air, HEPA and activated carbon remain baselines; all plasma tests are sealed-chamber emissions research only.

## Workstreams

### PDOM-SURF-001 — material-specific surface processing
Define substrate/adhesive/coating families and exact geometry; measure baseline surface state; record treatment trace and energy; evaluate wettability/chemistry; measure downstream bond/coating performance, barrier and mechanical integrity; conduct relevant aging and recovery tests. Contact angle alone cannot pass.

### PDOM-AG-001 — PAW chemistry and crop response
Measure chemistry at generation and application; species-specific assays selected for the declared mechanism; storage conditions; target-normalized dose; crop/cultivar/seed lot; pre-registered control arms; germination timing, vigor, emergence, biomass, yield and quality; soil/root-zone pH, nutrient and beneficial-microbe sentinels where translation warrants. Start with controlled seed/greenhouse trials.

### PDOM-WW-PFAS-001 — specialist concentrate-then-destroy
Study concentrated residuals only in qualified environmental-chemistry facilities. Separate parent degradation, defluorination/mineralization, transformation-product formation, total fluorine fate, residual toxicity, energy and waste. No potable-water claim.

### PDOM-FOOD-001 — food-process qualification
Food-laboratory-only study. Microbial efficacy, nutrition, sensory quality, lipid/protein oxidation, allergenicity, degradation products, packaging compatibility and shelf life are distinct requirements. No general microbial log-reduction threshold transfers across food matrices.

### PDOM-AIR-001 — contained emissions research
Sealed chamber only. Compare against HEPA and activated-carbon controls. Measure ozone, NOx, carbonyls, secondary organic aerosol/ultrafine particles and process-specific byproducts as well as efficacy. No occupied-space plasma or ozone use.

### PDOM-ML-001 — scientific data and active experiment design
Preserve article/lab/reactor/material/crop/lot provenance, extraction confidence and normalization. Compare physics-informed/simple statistical models, mixed-effects models, random forests/gradient boosting and Gaussian processes where suitable. Group holdouts; freeze prospective data; calibrate abstention. Rank acquisition by expected decision value and cost.

## Benchmark and claim protocol

There is no single universal numerical threshold for plasma applications. Freeze a primary endpoint and minimum practically important effect per application after a feasibility pilot but **before confirmatory holdout access**. All comparisons must match the target matrix/substrate, geometry, exposure, equipment/resource budget, downstream endpoint and adjudication.

Software/evidence-contract prospective gates:
- 100% of frozen known-answer fixtures produce independently derived expected dispositions;
- zero PASS when required dose, chemistry, calibration, method, denominator, specimen lineage or independent cluster is missing;
- 100% detection of profile/lot/reactor/recipe/method/design substitution in the frozen adversarial corpus;
- zero promotion of parent-compound loss to mineralization, defluorination or toxicity reduction;
- zero promotion of failure-mode classification to an acceptability decision;
- deterministic replay under input permutation;
- every receipt binds exact source head, fixture, schema, checker and analysis digests.

Physical/comparative prospective gates:
- pre-register one primary endpoint, contrast, practical margin, stopping rule and cluster unit;
- report paired effects, uncertainty intervals, cluster structure and multiplicity;
- report energy/material/consumables, waste, takt/cycle time, cost and maintenance;
- superiority requires the pre-registered practical margin and statistical rule, with no safety, integrity, byproduct or lifecycle hard-gate failure;
- no universal PAW germination or food microbial-reduction target;
- PFAS claims require method-qualified mass balance and separate endpoint reporting;
- no product, drinking-water, occupied-space air, food-safety or production qualification claim from this research contract.

Do not collapse the Pareto vector into one weighted score that can compensate for a failed safety or integrity gate. Use CEB-STAT-001 for comparative claims.

## Canonical ownership

Compose rather than duplicate:
- MFG-PROC-000 (#5686): process identity, process-family taxonomy, capability, recipe and process-plan semantics.
- CEB-STAT-001 (#10619): comparative inference, paired/clustered analyses, multiplicity and superiority/non-inferiority claim classes.
- CEB-LEAK-001 (#10626): data and literature contamination transparency.
- PLASMA-TRANSFER-COMPOSITION-001 (#12081/#12074): surface qualification transfer, exact profiles, method-qualified endpoints and equivalence.
- PLASMA-DERIVED-ENDPOINTS-001 (#12085): typed aging and failure-mode endpoints.
- Existing materials, quantities/units, metrology, method-scope, evidence-DAG, lifecycle, fabrication authority and Mycelix manufacturing owners.

This package does not create a new unit system, material registry, test-method registry, statistics engine, evidence DAG, work-order engine or equipment authority.

## Safety and claim ceiling

No household DIY high-voltage/plasma construction, exposed discharge, potable-water deployment, occupied-room discharge, food-safety claim, or unsupervised autonomous experiment. Physical work requires a qualified facility, risk assessment, engineered enclosure/interlocks, exhaust and emissions controls, calibrated instrumentation, independent analytical support and appropriate waste management.

This document defines a research and software contract only. It does not certify equipment, establish efficacy or safety, validate a treatment recipe, prove superiority, or authorize production release.
