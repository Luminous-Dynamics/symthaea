# Aero-commons Benchmark Programme — v0.1

**Status:** Proposed benchmark protocol; target values are engineering objectives, not measured results or certification criteria.  
**Date:** 2026-12-20  
**Related programme:** `AERO_COMMONS_PROGRAMME_V0_1.md`

## 1. Benchmark philosophy

Aero-commons should compete on an evidence-backed lifecycle workflow, not on an unsupported claim that one in-house solver is better than every established aerospace code.

Separate the questions:

1. Does the model or tool correctly solve its declared mathematical problem?
2. Does it reproduce accepted reference cases?
3. Does it correlate with physical measurements within declared uncertainty?
4. Is the model valid for the intended geometry, materials, conditions, and operating domain?
5. Are engineering decisions, manufacturing records, and maintenance actions traceable to the exact configuration?
6. Does the complete workflow improve cost, time, quality, repairability, and accessibility without weakening safety?

Every benchmark records the exact reference version, data licence, solver/build, geometry, mesh, settings, units, environment, hardware, seed, input/output digests, and claim ceiling.

A missing runner, skipped job, unavailable dataset, or unexecuted physical test is **not a pass**. Synthetic test success must remain labelled synthetic.

## 2. Benchmark families

| ID | Domain | Reference baseline | Main measures |
|---|---|---|---|
| AC-GEO | Aircraft geometry and CAD exchange | OpenVSP; STEP AP242; NIST STEP Analyzer | geometry/topology preservation, units, PMI, assembly/configuration mapping, deterministic exports |
| AC-AERO | Aerodynamics and CFD | NASA Common Research Model / AIAA Drag Prediction Workshops; CRM high-lift cases; SU2 and VSPAERO | CL, CD, CM, pressure distributions, convergence, grid sensitivity, compute cost, experimental uncertainty |
| AC-STR | Structures and materials | Analytical solutions, documented solver verification cases, FreeCAD/CalculiX and independent solvers | displacement/stress/frequency errors, mesh convergence, load-path agreement, material provenance |
| AC-MDO | Multidisciplinary design optimization | OpenMDAO reference problems and matched aero-structural/propulsion cases | feasibility, derivative accuracy, convergence, Pareto quality, reproducibility, evaluation budget |
| AC-ENE | Propulsion/electrical/thermal | AIRROAD demand/source contracts; measured motor, inverter and battery test fixtures | bus power/current/voltage, energy and thermal limits, reserve integrity, interval coverage, model-to-test residuals |
| AC-MFG | Manufacturing and quality | STEP AP242, QIF / ISO 23952, NIST conformance tools; controlled process coupons | geometry/PMI round-trip, measurement traceability, process capability, first-pass yield, scrap/rework, nonconformance closure |
| AC-MRO | Maintenance and reliability | ATA Spec 2000 / iSpec 2200; S1000D; NASA PCoE datasets for method development | traceability completeness, false releases, fault detection, lead time, RUL calibration, work-order closure, availability |
| AC-EVID | Safety/evidence/assurance | Symthaea assurance contracts; declared requirement/hazard baselines | missing-evidence detection, stale-artifact invalidation, configuration-mismatch rejection, false acceptance, audit completeness |
| AC-SPAT | Facilities and logistics | Sol-Atlas integration; synthetic and public facility datasets | location/provenance consistency, material availability, route feasibility, facility capability and inspection access |
| AC-LIFE | Lifecycle and commons outcomes | Matched conventional workflow baseline | total lifecycle cost, downtime, repair turnaround, material use, energy, local repairability and access cost |

## 3. Reference tools and datasets

**Current dated tool/data snapshot:** see [`AERO_COMMONS_REFERENCE_BASELINES_2026Q4.md`](AERO_COMMONS_REFERENCE_BASELINES_2026Q4.md). It records the 2026 versions, access/licensing caveats, and benchmark-freeze requirements. In particular, use NASA's DPW8 (2026) materials as the primary new drag-prediction campaign where case files and experimental reference data are actually available; retain older CRM workshop cases only as explicitly versioned regression tracks.

### Geometry, CAD and product definition

- **OpenVSP:** NASA-origin parametric aircraft geometry tool. Use its own documented model semantics; do not assume every OpenVSP aerodynamic capability is exposed through the GUI.
- **STEP AP242:** Neutral model-based engineering interchange, including geometry and product manufacturing information. Maintain round-trip test fixtures with assemblies and PMI.
- **NIST STEP File Analyzer and Viewer:** Independent inspection of STEP structure and PMI for interoperability tests.
- **QIF / ISO 23952:** Common quality-information representation connecting design, manufacturing and metrology. Use it for inspection plans, measurement results and links to master geometry where the applicable profile supports them.

### Aerodynamics

- **NASA Common Research Model (CRM):** Public benchmark geometry and computational/experimental reference material used in AIAA Drag Prediction Workshops. Prioritize exact-case DPW8 (2026) materials, with earlier DPW cases retained only as named historical regressions.
- **CRM high-lift configurations:** Use the AIAA CFD High-Lift Prediction Workshop datasets to test flap/slat and high-lift modelling. These are harder and should be evaluated separately from cruise drag prediction.
- **SU2:** Reference open-source CFD and PDE-constrained optimization code. Treat the exact release and solver settings as benchmark inputs.
- **VSPAERO:** Lower-cost aerodynamic analysis baseline for geometry screening. Do not compare a low-order VSPAERO result directly to high-fidelity CFD or wind-tunnel data without stating the fidelity difference.

### Structural analysis

Use at least three complementary layers:
1. analytical solutions for simple beams, plates, trusses, and vibration modes;
2. solver-to-solver comparison on matched discretisations and boundary conditions;
3. experimental coupon/component correlation with calibrated instrumentation.

FreeCAD's FEM workflow uses external meshing and solver tools such as CalculiX. It is a useful accessible integration baseline, not by itself evidence of aerospace structural qualification.

### MRO and prognostics

- ATA Spec 2000 and iSpec 2200 provide established aviation data-exchange concepts for maintenance execution, reliability and engineering/maintenance information.
- S1000D provides structured technical publication conventions and data modules.
- NASA PCoE turbofan C-MAPSS run-to-failure data can benchmark prognostic methods, but it is simulated engine degradation data. It is not a substitute for operator fleet data, a physical engine test, or validation of an aircraft-specific maintenance interval.
- NASA PCoE battery data can help develop cell/battery prognostic methods, but battery chemistry, pack design, thermal architecture and mission profile must match before any aircraft-level transfer claim.

## 4. Proposed target ladder

All numerical targets below are **proposed engineering goals** and must be refined after exact fixtures, measurement uncertainty, and matched industry baselines are frozen.

### AC-GEO — geometry and interchange

**Initial known-answer fixtures**
- Exact units, coordinate frames, reference dimensions and assembly relationships.
- STEP AP242 export/import across at least two independent toolchains.
- QIF inspection plan and result linked to the exact geometry/PMI revision.
- Deliberately corrupt or remove PMI, units, tolerances, serial identity and revision links.

**Targets**
- 100% of mandatory geometry/configuration identity checks pass on positive fixtures.
- 0 silent loss of safety-critical PMI, units, coordinate-frame declarations, or configuration identity.
- 100% of deliberately corrupted critical identity/PMI fixtures are rejected or explicitly incomplete.
- Geometry tolerances are evaluated against the reference model's declared tolerance, not a generic universal threshold.

### AC-AERO — aerodynamic validation

**Initial ladder**
1. VSPAERO sanity cases and analytical lifting-line/reference cases.
2. SU2 reproductions on a frozen subset of NASA CRM conditions.
3. High-lift cases using CRM-HL workshop references.
4. Independent turbulence/mesh/solver comparisons.
5. Wind-tunnel correlation only when geometry, conditions, instrumentation and measurement uncertainty are available.


### DPW8 first-case candidate and verification ladder

The official DPW8 overview lists the Joukowski airfoil, ONERA OAT15a, DPW-III W1/W2 wing-only grid-convergence/polar cases, and NASA CRM FEM validation as distinct verification activities. The workshop also defines separate NASA CRM wing/body, wing/body/tail and wing/body/pylon/nacelle configurations and working-group campaigns.

**Critical naming distinction:** the Scatter / Wind-Tunnel Environment working-group's steady CRM cruise **Test Case 2a** is not the Static Deformation working-group's coupled CFD/FEM **Test Case 2a(E)**. The parenthetical `(E)` distinguishes the elastic/FSI case. Do not combine their datasets, operating points or grids.

**AERO-A0 — analytical and implementation verification**
- Reproduce the Joukowski airfoil verification case before using it as a validation claim.
- Check unit conversion, axes, signs, reference area/chord, coefficient transformations and mesh determinism.
- Smoke tests against VSPAERO/SU2 are code/tool checks only, not physical validation.

**AERO-A1 — established numerical verification / historical regression**
- Reproduce DPW-III wing-only W1/W2 grid-convergence and polar cases.
- Reproduce ONERA OAT15a as a separate airfoil case family.
- Pin workshop year, geometry revision, reference conditions, transition/turbulence assumptions, grid family and exact dataset revision.
- Never mix DPW6/7/8 values into one undifferentiated leaderboard.

**AERO-A2 — DPW8 Scatter / Wind-Tunnel Environment Test Case 2a: steady CRM wing/body**
- NASA CRM wing/body cruise, steady CFD verification.
- Published point (current Scatter WG v3): Mach 0.85; chord Reynolds number 5.0 million (LoQ); angle of attack 2.50°; static temperature 100 °F (559.67 °R / 310.928 K).
- Geometry: committee-supplied NASA CRM configuration with deformed-wing matching condition.
- Working-group RANS prescription: French Vanilla Spalart–Allmaras negative (SA-neg), all terms; adiabatic wall; residual convergence to approximately 1e-10. The case also specifies gamma=1.4, Pr=0.72, Pr_t=0.90 and farfield nu-tilde/nu=3; pin the case-sheet revision and exact solver options.
- Grid family: `DPW8/Scatter/Test_Case_2`; six levels (Tiny, Coarse, Medium, Fine, Extra-fine, Ultra-fine), four required and six desirable.
- Case-description reference values: semispan reference area 297,360.0 in²; reference chord 275.8 in; semispan 1,156.75 in; moment center (1325.90, 0.00, 177.95) in. Preserve the workshop's exact coordinate and coefficient conventions.
- Compare force/moment coefficients, sectional pressure coefficients, residuals and grid sensitivity separately. Audit exact files, source rights/access, units, grid identity and configuration before computing.

**AERO-A3 — DPW8 Static Deformation Test Case 2a(E): coupled CFD/FEM**
- Separate working-group campaign starting from unloaded (jig / wind-off) geometry and grid.
- Published point: Mach 0.85; Reynolds number 5.0 million (LoQ); dynamic pressure 1,384 psf; static temperature 120.0 °F (322.04 K); target lift coefficient 0.5000 ± 0.0001 (angle of attack approximately 2.75°).
- Use the distinct `DPW8/Static_Deformation/Test_Case_2` grid family and committee-supplied NASA CRM FEM model.
- Bind unloaded, rigid pre-deformed and elastic deformed geometry identities, FEM/CFD model revisions, transfer operators, loads, constraints, span stations, displacements, residuals and experimental references in one manifest.

**AERO-A4 — DPW8 Static Deformation Test Case 2b(E): elastic FSI alpha sweep**

Treat the 2b(E) sweep as a third separate task. Freeze its prescribed alpha schedule, solver communication protocol, convergence criteria, structural model and transfer map from the official working-group definition.

**AERO-A5 — buffet and unsteady flow**

Buffet and ONERA OAT15a are distinct cases, not additional cruise points. Preserve time step, sampling, transition/turbulence assumptions, spectral estimator, probe locations and observation windows. Keep AIAA high-lift cases in their own benchmark family.

For all tracks, report iterative convergence, grid convergence, model-form uncertainty and experimental comparison as separate quantities. No universal drag-error threshold is valid across these different case families.

### AC-STR — structures and materials

**Initial ladder**
- Analytical cantilever beam and plate deflection.
- Linear static stress concentration and modal frequency cases.
- Mesh-refinement and boundary-condition sensitivity.
- Material coupon and joint cases with documented material/process provenance.
- Component tests only when a suitable test article, fixture and calibrated instrumentation exist.

**Targets**
- Analytical test fixtures meet predeclared numerical error tolerances.
- Mesh-refinement reports demonstrate convergence or explicitly report non-convergence.
- Material properties are always linked to source, batch/lot, environmental condition, process state and allowable basis.
- No structural-life or fatigue approval is inferred from a single static finite-element result.

### AC-MDO — multidisciplinary optimization

Use OpenMDAO as a strong reference for coupled analysis, derivative assembly, and optimization. Aero-commons should focus on reusable manifests, assurance, and transparent trade spaces.

**Targets**
- Analytical gradient fixtures: relative derivative error at or below (10^{-6}) where numerically well-conditioned.
- All candidate optima re-evaluated against declared hard constraints and independent check formulations.
- Zero accepted benchmark designs with an unreported hard-constraint violation.
- Report Pareto fronts, sensitivity, uncertainty, model fidelity, compute budget, and failed/invalid evaluations.
- Include robust and reliability-based design methods where defensible distributions and correlations exist; do not transform unknown bounds into probabilities.

### AC-ENE — propulsion, electrical and thermal systems

Extend the AIRROAD contract to cover propulsion-source, DC bus, storage, cooling, auxiliary loads, mission segments, state-of-charge/state-of-health and protected reserve.

**Targets**
- 100% of mission segments have exact configuration and time-interval identity.
- Missing, duplicate, stale or mismatched source capability remains UNKNOWN/non-pass.
- Adverse mission cases preserve declared protected reserves or explicitly report infeasibility.
- Compare model residuals against held-out bench data over temperature, load, state-of-charge and ageing conditions.
- Build a requirement-to-source mapping for applicable electrical-load and power-source-capacity analysis standards. FAA's 2026 Part 23 MOC notice lists ASTM F2490-20 with FAA changes for cited Part 23 amendments; preserve each change and applicability limit in a project-specific standards applicability record.
- Include the F2490-20 concerns relevant to the declared architecture (criticality-based worst-case assumptions, system safety assessment, lithium-ion battery data and continued-airworthiness instructions) in the benchmark manifest where applicable.
- Do not infer cell/pack safety or aircraft airworthiness from adapter arithmetic tests. The FAA notice is a scoped MOC reference, not blanket approval for all aircraft or pack designs.

### AC-MFG — manufacturing and inspection

**Initial ladder**
- STEP/QIF exchange and PMI conformance.
- Controlled material-lot genealogy fixtures.
- Machine/tool calibration and process revision fixtures.
- Coupon process studies and dimensional inspection.
- Repeatability/reproducibility study for measurement systems.
- Nonconformance, rework, concession and corrective-action exercises.

**Targets**
- 100% traceability for mandatory safety-critical material/process/inspection records.
- Zero duplicate active serials or ambiguous installed-part identities.
- Zero unapproved process/material substitution accepted by the evidence gate.
- Report first-pass yield, scrap, rework, cycle time, cost, and process capability separately.
- Set statistical process capability targets only after the characteristic, measurement system, distribution, sampling plan and customer/regulatory requirement are defined.

### AC-MRO — maintenance and reliability

**Initial ladder**
- Deterministic hours/cycles/starts/damage accounting.
- Work-order and maintenance-task closure.
- Component removal/installation and serial genealogy.
- Independent inspection and sign-off.
- Required ground/functional test and evidence freshness.
- Controlled return-to-service review.
- Prognostic method tests using public datasets, then aircraft-specific held-out data.

**Targets**
- 100% of required maintenance tasks and sign-offs are traceable to the aircraft configuration and work package.
- 0 false releases on at least 10,000 deliberately adversarial negative fixtures before considering the software gate mature. This is a software test target, not a real-world probability-of-failure claim.
- 100% of self-inspection and required independent-inspection violations in fixtures are detected.
- RUL models report MAE/RMSE, calibration, prediction intervals, false-alert rate, missed-event rate, useful lead time, cohort transfer, and uncertainty by operating domain.
- No RUL-driven interval extension or deferral unless separately validated and approved by the responsible authority.

### AC-EVID — assurance and evidence integrity

**Adversarial controls**
- missing artifact;
- stale calibration;
- stale maintenance manual or inspection procedure;
- mismatched aircraft configuration;
- duplicate serial;
- wrong material lot;
- missing special-process approval;
- self-inspection where independent inspection is required;
- failed or out-of-tolerance test;
- invalid authority or expired credential;
- changed design/model/software invalidating downstream evidence;
- corrupted manifest, signature or hash;
- partial fleet update and rollback mismatch;
- conflicting measurements or common-mode data source.

**Targets**
- 100% detection of the frozen critical negative-control suite.
- 0 false `SUPPORTED` outcomes on the frozen hard-negative fixtures.
- Every supported claim can be replayed from an immutable manifest and exact input digests.
- Independence is supported by an explicit organisational and technical dependency model, not merely by different tool names or nominal reviewer IDs.

### AC-LIFECYCLE — end-to-end digital-thread replay

This benchmark is distinct from CFD, structural, manufacturing and maintenance domain benchmarks. It measures whether evidence and identity remain coherent across adapters and lifecycle transitions.

**Initial ladder**
1. Definition → material specification → material lot → manufacturing plan → process execution.
2. Serialised part → calibrated measurement → independent inspection → part acceptance.
3. Part acceptance → exact aircraft configuration → installation position → maintenance event.
4. Maintenance event → closed work order → required functional test → evidence-completeness review.
5. Supersession/invalidation drill: change a design, material, calibration, toolchain, supplier credential or authority snapshot and calculate the exact downstream claims that must become incomplete or contradicted.
6. Offline export/import: transfer one complete bundle to a disconnected verifier and re-run schema, payload, artifact and dependency checks without mutable network dependencies.

**Targets**
- 100% of mandatory nodes in the frozen lifecycle fixture have typed identities and explicit source-system ownership.
- 0 duplicate active serials, ambiguous part-definition/part-instance substitutions, or unbound installed positions.
- 100% detection of frozen configuration, genealogy, stale-calibration, artifact-tamper and authority-scope negative controls.
- 100% of affected downstream claims are invalidated after a mandatory dependency changes; no unaffected claim is silently rewritten.
- 100% of bundle artifact bytes and sizes reproduce from the content-addressed offline package.
- No loss of native source status, issue codes, units, coordinate frames, uncertainty or claim ceilings during round-trip adapter mapping.
- Report export/import time, verifier effort, storage overhead, number of manual re-entry steps, and unresolved references separately.

**Fair SOTA comparison**
Compare an equivalent multi-system lifecycle workflow with established PLM/MES/QMS/MRO practices only after obtaining a representative, authorised reference process. Compare manual data re-entry, configuration mismatches found, evidence retrieval time, audit effort, change-impact completeness, traceability coverage and total integration/operating cost. A synthetic bundle is a software plumbing benchmark, not proof of industrial time or cost savings.

**Standards applicability registry sub-track**
- Map each project requirement to the applicable jurisdiction, product category, regulation/standard revision, accepted means of compliance, authority decision/effective date, scope, deviations and source digest.
- Exercise stale-edition, wrong-jurisdiction, out-of-scope product, withdrawn authority decision and missing project certification-basis negative controls.
- Require a competent human authority for applicability determinations. The registry preserves the determination and its basis; it does not autonomously select the certification basis.

## 5. Cross-domain lifecycle metrics

Do not optimize one dimension while externalizing cost or risk to another.

| Metric | Definition | Required controls |
|---|---|---|
| Requirement-to-evidence coverage | Required claims with complete, current, verified evidence / total required claims | Claim criticality and scope must be declared |
| Configuration traceability | Installed serialised items linked to exact approved configuration / total applicable items | No orphan or duplicate identity |
| Design iteration cost | Engineering cost per accepted requirement closure | Include review and verification effort |
| Design-to-inspection latency | Time from controlled design release to complete inspection evidence | Separate calendar and active time |
| First-pass yield | Parts accepted without rework / parts entering process | Stable definitions and sampling |
| Scrap and rework burden | Material, machine time and cost spent on scrap/rework | Capture rework loops and supplier returns |
| MRO turnaround | Ground time attributable to maintenance, split by cause | Exclude unrelated operational delay |
| Dispatch/mission availability | Available eligible time / scheduled eligible time | State denominator and exclusions |
| Maintenance alert quality | Precision, recall, lead time and false-alert rate | Avoid leakage between training/test units |
| Lifecycle cost | Design + manufacture + operation + maintenance + retirement cost | Common currency/base year and utilisation |
| Energy intensity | Energy per flight hour and per useful payload-distance | Include reserves, ground operations and charging |
| Repairability | Share of declared failure modes with an approved, accessible repair path | Does not imply repair approval for unapproved repairs |
| Commons accessibility | Cost and effort to obtain, inspect, modify and reproduce the engineering package | Licence, tooling and skill assumptions declared |

## 6. How to compare to industry fairly

### Matched comparison protocol

For each benchmark, compare the same:
- geometry, requirements and configuration;
- materials and allowables;
- boundary conditions and environmental cases;
- solver fidelity and convergence criteria;
- manufacturing volume, quality requirements and inspection plan;
- operator utilisation, maintenance scope and spare-parts assumptions.

Report both absolute results and the baseline's own uncertainty. Do not compare a conceptual model against a production-certified aircraft, or a synthetic maintenance dataset against a real airline fleet, as if they were equivalent.

### What to benchmark against

- **Engineering tools:** OpenVSP/VSPAERO, SU2, OpenMDAO, FreeCAD/CalculiX and independent reference formulations.
- **Manufacturing data:** STEP AP242, QIF / ISO 23952, NIST tools and qualified metrology processes.
- **Maintenance exchange:** ATA Spec 2000, iSpec 2200 and S1000D.
- **Quality and assurance processes:** the applicable aviation quality-management, development-assurance, safety-assessment, production and maintenance requirements for the product and jurisdiction.
- **Commercial lifecycle workflows:** compare with established PLM/MRO processes only when equivalent programme scope, permissions, service levels, audit requirements and lifecycle cost can be obtained.

### Where Aero-commons should aim to win

1. **Interoperability:** fewer manual re-entry points and no silent loss of configuration or measurement meaning.
2. **Reproducibility:** independent engineers can replay the same published analysis from a pinned manifest.
3. **Evidence quality:** fewer unsupported claims, visible uncertainty and immediate invalidation when dependencies change.
4. **Lifecycle continuity:** one traceable identity chain from design and material lot through manufacturing, installation, operation, repair and retirement.
5. **Accessibility:** lower entry cost for small engineering groups and qualified local manufacturing/maintenance capability.
6. **Repairability:** repair constraints and records considered at design time instead of discovered late.
7. **Commons governance:** transparent licensing, contributions, provenance, attribution and stewardship without bypassing regulatory obligations.

Do not claim to beat commercial CFD, PLM, or MRO systems until matched benchmark evidence exists. The strongest early competitive position is a better open lifecycle workflow, not a premature solver leaderboard claim.

## 7. Benchmark result schema

Each benchmark run should produce a machine-readable manifest containing at least:

- benchmark ID and version;
- case ID, expected claim level, and status;
- source repository commit and all submodule/tool revisions;
- geometry, configuration, material and dataset digests;
- solver name/version, build flags, environment and hardware;
- mesh/fixture generator and quality report;
- boundary conditions, units, reference frames and operating point;
- parameter values, random seeds, time steps, convergence tolerances and solver logs;
- expected reference values, uncertainty and provenance;
- measured results, residuals, numerical error, sensitivity and uncertainty;
- negative controls, pass/fail/incomplete details, and known limitations;
- reviewers, independence declarations, and approval authority where required.

Canonical outcome semantics: `PASS`, `FAIL`, `INCOMPLETE`, `NOT_APPLICABLE`, `REFUSED`. Do not use a single green state for jobs that were queued, skipped, or not executed.

## 8. Prioritised implementation backlog

### P0 — immediate, runner-independent

- [ ] Freeze the repository inventory and cross-project ownership map.
- [ ] Define aircraft, configuration, assembly, part-definition, serial, batch, process, inspection, work-order, claim and evidence IDs.
- [ ] Define evidence-state and claim-ceiling enums in a language-neutral contract.
- [ ] Create synthetic positive/negative lifecycle fixtures.
- [ ] Extend Symthaea return-to-service fixtures with manufacturing genealogy, calibration and QIF/STEP references.
- [ ] Create one deterministic AIRROAD campaign manifest joining mission, aircraft configuration, bus demand, source capability and output evidence.
- [ ] Document all external standards' versions, licence/access requirements and exact mappings.

### P1 — integration adapters

- [ ] OpenVSP/VSPAERO geometry and analysis manifest.
- [ ] SU2 run manifest, convergence and CRM reference-case adapter.
- [ ] OpenMDAO campaign manifest and constraint/derivative reports.
- [ ] STEP AP242 import/export and NIST conformance test adapter.
- [ ] QIF inspection-plan/result adapter.
- [ ] S1000D and ATA maintenance-document / work-package reference adapter.
- [ ] Mycelix provenance/authority event bridge.
- [ ] Sol-Atlas facility/site identity bridge.

### P2 — physical correlation

- [ ] Calibrated motor/inverter/battery test datasets.
- [ ] Structural coupon and joint datasets with traceable material/process provenance.
- [ ] Dimensional metrology and inspection system studies.
- [ ] Qualified independent review of model applicability and uncertainty.
- [ ] Physical validation campaigns only under approved test plans and responsible organisations.

## 9. Source register

- Existing subsystem integration boundaries: [AERO_COMMONS_EXISTING_SYSTEM_INTEGRATION_V0_1.md](AERO_COMMONS_EXISTING_SYSTEM_INTEGRATION_V0_1.md)
- Synthetic component lifecycle demonstration: [AERO_COMMONS_COMPONENT_LIFECYCLE_DEMO_V0_1.md](AERO_COMMONS_COMPONENT_LIFECYCLE_DEMO_V0_1.md)
- Current dated tools, standards and DPW8 baselines: [AERO_COMMONS_REFERENCE_BASELINES_2026Q4.md](AERO_COMMONS_REFERENCE_BASELINES_2026Q4.md)


- Current dated tool and benchmark availability snapshot: [`AERO_COMMONS_REFERENCE_BASELINES_2026Q4.md`](AERO_COMMONS_REFERENCE_BASELINES_2026Q4.md)
- NASA Langley DPW8 (2026) grid directory: https://dpw.larc.nasa.gov/DPW8/
- DPW8 test-case overview: https://www.aiaa-dpw.org/TestCases/overview.html
- DPW8 detailed case definitions: https://www.aiaa-dpw.org/TestCases/testcases.html
- DPW8 Scatter WG Test Case 2a v3 (100°F, SA-neg all terms, adiabatic wall): https://www.aiaa-dpw.org/WorkingGroups/Group1/TestCases/scatter-case2a-v1.pdf
- DPW8 Static Deformation Test Cases 2a(E)/2b(E): https://www.aiaa-dpw.org/WorkingGroups/Group2/TestCases/staticdeformation-case2aE-2bE-v1.pdf
- DPW8 test-case overview and verification activity: https://www.aiaa-dpw.org/TestCases/overview.html
- DPW8 Test Case 2a case-description slide: https://www.aiaa-dpw.org/presentations/workshop2026/202-Rider-TestCases-StaticDeformation.pdf
- OpenVSP 3.57.0 (2026-11-22): https://openvsp.org/blogs/announcements/2026/11/22/openvsp-3-57-0-released
- SU2 8.6.0 (2026-10-30): https://github.com/su2code/SU2/releases/tag/v8.6.0
- OpenMDAO 3.46.0 (2026-12-16): https://github.com/OpenMDAO/OpenMDAO/releases/tag/3.46.0
- ISO 23952:2020 current-status confirmation (2026): https://www.iso.org/standard/77461.html

- NASA OpenVSP: https://github.com/OpenVSP/OpenVSP
- NASA VSPAERO basics: https://www.nasa.gov/reference/openvsp-vspaero-basics/
- SU2 releases and capabilities: https://github.com/su2code/SU2 and https://su2code.github.io/
- OpenMDAO documentation/releases: https://openmdao.github.io/ and https://openmdao.github.io/OpenMDAO/
- NASA Common Research Model: https://commonresearchmodel.larc.nasa.gov/
- NASA/AIAA CFD High-Lift Prediction Workshop: https://www.nasa.gov/reference/aiaa-cfd-high-lift-prediction-workshop/
- STEP AP242 overview: https://www.prostep.org/en/medialibrary/fact-sheets/iso-10303-242-step-ap242
- NIST STEP tools: https://www.nist.gov/ctl/smart-connected-systems-division/smart-connected-manufacturing-systems-group/step-nist and https://www.nist.gov/services-resources/software/step-file-analyzer-and-viewer
- QIF / ISO 23952: https://qifstandards.org/
- S1000D: https://s1000d.org/ and https://public.s1000d.org/
- ATA Spec 2000 and iSpec 2200: https://ataebiz.org/spec-2000/ and https://ataebiz.org/standards/
- NASA Prognostics Center of Excellence datasets: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
- FAA 14 CFR Part 23 (2026): https://www.govinfo.gov/app/details/CFR-2026-title14-vol1/CFR-2026-title14-vol1-part23
- FAA Part 145 (2026): https://www.govinfo.gov/content/pkg/CFR-2026-title14-vol3/xhtml/CFR-2026-title14-vol3-part145.html
- EASA CS-23 Amendment 6 (May 2026): https://www.easa.europa.eu/en/document-library/easy-access-rules/easy-access-rules-normal-category-aeroplanes-cs-23
- SAE ARP4754B: https://saemobilus.sae.org/standards/arp4754b-guidelines-development-civil-aircraft-systems

## 10. Regulatory and assurance note

The benchmark programme is not a substitute for determining the applicable certification basis, means of compliance, development-assurance objectives, safety assessment, approved design data, production approval, maintenance approval, personnel authorization, or operating rules.

Regulatory requirements vary by aircraft category, operation, jurisdiction, and design novelty. As of this document's date, the 2026 U.S. Code of Federal Regulations includes 14 CFR Part 23 and Part 145; EASA published CS-23 Amendment 6 with updated AMC/GM in May 2026; and FAA accepted means of compliance for Part 23 include conditions and scope limitations. Powered-lift and novel designs require separate applicability review.

No benchmark result or software disposition alone authorizes fabrication, installation, maintenance release, or flight.
