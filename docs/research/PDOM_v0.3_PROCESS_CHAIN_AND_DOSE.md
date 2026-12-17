# PDOM v0.3 — process chains and application-specific dose

**Date:** 17 December 2026  
**Status:** research contract and synthetic validator; no physical qualification claimed.  
**Tracking:** #14522 / draft PR #14523.

## Strategic change

Move from "plasma equipment plus application" to **evidence-qualified process chains**. The process-to-outcome object binds:
- equipment, material/liquid matrix, lot, geometry and calibration;
- delivered exposure and chemistry at the target/application time;
- one or more specialized stages with exact input/output state identifiers;
- outcome method, specimen/lot/cluster design and analysis;
- byproducts, safety, uncertainty, waste and lifecycle evidence.

The optimization target is a qualified useful outcome over the complete chain—not generator power, exposure time, contact-angle reduction or parent-compound disappearance in isolation.

## New science incorporated

### Biological redox exposure is not one scalar

The December 2026 review by Kordrostami et al. describes biological redox dose through four dimensions:
- **C:** species-resolved external chemical exposure;
- **K:** chemical time course, storage and target contact;
- **A:** accessibility and delivery geometry;
- **B:** pretreatment organism state and redox context.

This is an exposure/context descriptor, not a universal scalar or a directly measured intracellular dose. Amount per seed/target and concentration–time integral must be reported separately where measured. Loss from the bathing solution cannot be called uptake without a mass balance and controls. DOI: https://doi.org/10.1016/j.arres.2026.100211

The September 2026 PAW reporting framework likewise says chemistry at application matters: pH, conductivity, ORP, H2O2, nitrite, nitrate and ozone where relevant, plus matrix, energy, storage and delivery. ORP alone is not species-specific dosimetry. DOI: https://doi.org/10.1002/ppap.70259

### PAW effects are heterogeneous

A 2026 meta-analysis of 164 PAW studies found a pooled +13% germination-percentage estimate whose confidence interval crossed zero; heterogeneity was high. Positive pooled germination-rate/root-length estimates were also highly heterogeneous. PDOM therefore requires crop-, cultivar-, lot-, matrix- and exposure-specific validation, not universal growth claims. DOI: https://doi.org/10.3389/fpls.2026.1754073

### PFAS motivates complementary process chains

A tandem PFOA study available online from 15 November 2026 reported approximately 90% defluorination for plasma + boron-doped-diamond electrochemistry versus approximately 59% and 60% for the individual steps, and approximately 92% in secondary wastewater effluent. The journal issue is dated 1 January 2027; this is an online-first result as of 17 December 2026. These are study-specific results, not universal PFAS SOTA. DOI: https://doi.org/10.1016/j.cej.2026.184246

A 10 December 2026 Water Research study of 28 PFAS examines structural decoupling between degradation and defluorination. DOI: https://doi.org/10.1016/j.watres.2026.127515

A review published 13 December 2026 emphasizes transformation products and possible transient toxicity increases. Parent-compound disappearance is not detoxification. DOI: https://doi.org/10.1007/s44274-026-01281-3

### Industrial surface-plasma controls are already strong

Plasmatreat PCU documents generation, gas-flow, power, pressure and plasma-stability monitoring, current/voltage and optical monitoring, process records, recipes and application-specific verification. Surfx Atomflo documents RF power/gas/temperature control, forward/reflected power matching, recipes, alarms, data logging and inline integration. A dashboard, alarm or recipe logger is not differentiation.

Sources:
- https://www.plasmatreat.com/en/products-and-services/process-control
- https://www.surfxtechnologies.com/products/atomflo-int/
- https://www.surfxtechnologies.com/wp-content/uploads/2023/08/AFC-600-Datasheet-1.4.pdf

Luminous should compete on cross-vendor process passports, independently qualified downstream outcomes, state handoff, cross-lot/head/site transfer, byproduct/mass-balance evidence and lifecycle cost. Do not claim vendors lack application validation.

## Paradigm shifts

1. Settings → delivered state and application-time chemistry.
2. Scalar dose → typed C/K/A/B exposure context; do not collapse incomparable units into one number.
3. Single-stage processing → complementary process chains with exact state handoffs.
4. Parent loss → transformation products, defluorination, mass balance and toxicity.
5. Pooled averages → crop/material/matrix-specific transfer envelopes.
6. Efficacy-only optimization → constrained Pareto outcomes including integrity, safety, energy, cost, waste and maintenance.
7. Information gain → expected decision value and reduced false-safe risk per experiment cost.
8. Static qualification → dependency-scoped invalidation after material, reactor, calibration, method or software changes.

## Workstream priorities

- **PDOM-SURF-001:** downstream aged bond/coating/printing performance; contact angle remains an intermediate endpoint; track barrier/permeability and mechanical integrity.
- **PDOM-AG-001:** PAW chemistry at application plus C/K/A/B context, chemistry-matched controls, seed/crop outcomes, nutrient and soil/microbiome sentinels.
- **PDOM-PFAS-001:** specialist-laboratory concentrate/transform/polish chain; parent analytes, transformation products, fluorine inventory, mass balance, residual toxicity, whole-train energy and waste.
- **PDOM-FOOD-001:** qualified food laboratory; microbial efficacy, nutrition, sensory quality, oxidation, allergenicity, packaging and storage are separate endpoints.
- **PDOM-AIR-001:** sealed chamber only; HEPA + activated carbon baseline; measure ozone, NOx, carbonyls and secondary aerosol. No occupied-room claim.
- **PDOM-ML-001:** leave-one-paper/lab/reactor/material/crop-family-out and prospective holdouts; calibration, selective risk, OOD detection, worst-group error and decision regret.

## Benchmarks

There is no universal scalar SOTA across these domains. Freeze one primary endpoint and a practically important margin per application after feasibility work but before confirmatory holdout access.

For surface treatment, compare the best feasible incumbent under matched substrate, geometry, adhesive/coating, aging and production conditions. Measure aged downstream performance, integrity penalty, process-window width, lot/head/site variation, energy/part, scrap/yield and requalification cost.

For PAW, compare untreated, sham, pH-, nitrate/nutrient- and species-matched controls where applicable. Measure application-time chemistry, target amount/flux, C/K/A/B context, crop-specific outcomes and equal-N counterfactuals where nutrition is relevant.

For PFAS, use the tandem PFOA result as a study-specific reproduction target, then measure parent reduction, short-chain intermediates, non-target products, fluoride/total-fluorine inventory, mass-balance recovery, toxicity and whole-train energy. Do not generalize the 90% result to all PFAS or call it complete mineralization.

Common software contract gates: 100% exact dispositions on frozen synthetic fixtures; zero PASS when dose, chemistry, calibration, method, denominator, stage lineage or required mass-accounting references are absent; 100% detection of registered duplicate IDs, cycles and state-handoff contradictions; zero prohibited claim promotion; deterministic replay. These are software tests, not physical results.

Physical superiority requires paired/cluster-aware inference, preregistration, multiplicity handling, uncertainty intervals and hard safety/integrity gates. No weighted composite may offset a failed hard gate. Compose with CEB-STAT-001 #10619.

## Ownership

Reuse MFG-PROC-000 #5686, CEB-STAT-001 #10619, CEB-LEAK-001 #10626, plasma transfer #12081/#12074, derived endpoints #12085, and existing material/metrology/evidence-DAG/lifecycle/manufacturing owners. This work does not create a second process ontology, unit system, statistical engine, material registry or evidence DAG.

Symtropy evaluates models and constraints; Symthaea proposes experiments but cannot authorize physical operations; Mycelix preserves identity/provenance/authority; Sol-Atlas supplies environmental context; Luminous Platform maintains the lifecycle thread; LEAM integrates energy/power electronics.

## Claim ceiling

The v0.3 corpus is synthetic. A STRUCTURALLY_COMPLETE_NOT_QUALIFIED result is only structural consistency. No physical efficacy, chemical mechanism, safety, product, food, potable-water, occupied-air, regulatory or production claim is established.
