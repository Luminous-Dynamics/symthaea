# Aero-commons Reference Baselines and Availability — 2026 Q4

**Snapshot date:** 2026-12-20  
**Status:** Research inventory; versions and availability are time-stamped and must be rechecked before a controlled benchmark campaign.

This document records public reference tools, benchmark datasets, standards, and access caveats that materially affect Aero-commons planning. A published release is not automatically a validated engineering baseline. A public dataset is not automatically licensed for redistribution or suitable as a truth source.

## 1. Current open engineering toolchain

| Domain | Reference | Latest verified point in this snapshot | Use in Aero-commons | Important caveat |
|---|---|---|---|---|
| Parametric aircraft geometry | NASA OpenVSP | 3.57.0, released 2026-11-22 | Parametric configuration generation, geometry exchange, early aerodynamic screening | Pin the exact release and geometry file. Verify the current licence and dependency terms before redistribution or bundling. |
| CFD / adjoint optimisation | SU2 | 8.6.0, released 2026-10-30 | Compressible CFD, adjoints, optimisation, solver comparison and research reproducibility | SU2 download page identifies LGPL-2.1. Binary builds omit some discrete-adjoint capability; source builds and configuration must be captured. |
| Multidisciplinary optimisation | OpenMDAO | 3.46.0, released 2026-12-16 | Coupled multidisciplinary workflows, design variables, constraints, derivatives, robust trade studies | OpenMDAO orchestrates models; it does not replace the underlying aero, structures, propulsion or certification evidence. |
| JSON Schema validation | Rust `jsonschema` | 0.66.1 | Offline Draft 2020-12 validation, with explicit format assertion | Pin exact crate and feature set; forbid external schema fetches for controlled validation. |
| JSON canonicalisation | Rust `reallyme-codec-jcs` | 0.4.9 | RFC 8785 payload canonicalisation and duplicate-member rejection | Confirm dependency feature unification does not enable unsupported `serde_json/arbitrary_precision`; retain RFC test vectors. |

### Version pinning policy

A benchmark manifest must record:
- exact tool name, semantic version, source revision, build flags and binary digest;
- operating system, architecture, compiler/runtime and dependency lockfile;
- solver model, numerical options, mesh generation recipe, convergence criteria and environment;
- source geometry, material and boundary-condition digests.

A moving `latest` URL is not a reproducible software dependency. Do not silently upgrade reference solvers during a comparison campaign.

## 2. Aerodynamic reference campaign: prioritize DPW8 (2026)

NASA Langley’s official Drag Prediction Workshop grid directory now lists DPW8 as the Eighth Drag Prediction Workshop (2026). The public directory lists DPW8 material areas including:
- Buffet;
- ONERA OAT15A;
- Scatter;
- Static Deformation;
- Test Environment.

This is a more relevant current benchmark anchor than treating an older CRM campaign as the only current public drag-prediction reference. It does **not** mean every DPW8 case, experimental data table, uncertainty statement or permitted use has already been ingested into Aero-commons. Each file and case must be audited separately.

### Recommended aerodynamic ladder

DPW8's official test-case overview provides a useful internal verification ladder: Joukowski airfoil; ONERA OAT15a; DPW-III wing-only grid convergence/polar cases; and NASA CRM FEM validation. It also defines CRM wing/body, wing/body/tail, and wing/body/pylon/nacelle configurations with separate grid-convergence, polar, wind-tunnel-environment, static-deformation and buffet workstreams.

**AERO-A0 — implementation verification**
- Analytical lifting-line / thin-airfoil fixtures with carefully stated assumptions.
- Reproduce the workshop's Joukowski airfoil verification case before using it as a validation claim.
- Unit, axes, sign, reference-area and coefficient-conversion tests.
- Mesh generation determinism and mesh-quality reports.
- Basic VSPAERO / SU2 smoke cases only; no claim that tool agreement is physical validation.

**AERO-A1 — established numerical verification / historical regression**
- Reproduce the DPW-III wing-only verification cases (W1/W2) for grid convergence and the listed angle-of-attack polar points.
- Reproduce the ONERA OAT15a verification case as a separate airfoil family.
- Retain selected earlier CRM/DPW cases as historical regression fixtures where data and case definitions are fully pinned.
- Preserve original workshop year, geometry revision, Reynolds/Mach conditions, transition assumptions, turbulence model, grid families and reference data.
- Never mix a DPW6, DPW7 and DPW8 reference point into one undifferentiated leaderboard.

**AERO-A2 — DPW8 Scatter / Wind-Tunnel Environment Test Case 2a: steady CRM wing/body**

Do not conflate this with Static Deformation Test Case 2a(E) below. The working groups use overlapping case numbers; the parenthetical `(E)` identifies a separate elastic/FSI exercise.

- Case: NASA CRM wing/body cruise, steady CFD verification.
- Published point (current Scatter WG v3 case sheet): Mach 0.85; chord Reynolds number (5\times10^6); angle of attack 2.50°; static temperature 100°F (559.67°R / 310.928 K).
- Working-group steady-RANS prescription: French Vanilla Spalart–Allmaras negative (`SA-neg`), all terms; adiabatic wall; residual convergence to approximately (10^{-10}) as described by the case sheet. Exact solver options and stopping criteria must be transcribed from the selected case revision.
- Other stated reference constants: gamma=1.4; Pr=0.72; Pr_t=0.90; farfield nu_tilde/nu=3. Sutherland-law values in the case sheet: mu0=1.716e-5 kg/(m s), T0=491.6 deg R, S=198.6 deg R. Reproduce the case-sheet viscosity calculation exactly; do not round or silently substitute another atmospheric reference.
- Geometry: NASA CRM wing/body configuration with the Low-Quality (LoQ) aero-elastic deflections measured in the European Transonic Windtunnel (ETW); use the appropriate committee geometry for the declared operating point.
- Grid family: `DPW8/Scatter/Test_Case_2`; L1 Tiny, L2 Coarse, L3 Medium, L4 Fine, L5 Extra-fine, L6 Ultra-fine. Four are required and six are desirable.
- Case-description reference values: semispan reference area 297,360.0 in²; reference chord 275.8 in; semispan 1,156.75 in; moment center (1325.90, 0.00, 177.95) in. Preserve the workshop coordinate and coefficient conventions.
- Comparison data listed by the Scatter WG include NTF197, NTF215, NTF229 and Ames216 records. Audit the exact run IDs/data files and their uncertainty before making experiment comparisons.
- Freeze the case-sheet revision, geometry, grid level, exact solver settings, wall/transition/turbulence assumptions, residual histories and output sampling. Do not replace residual convergence with a single generic threshold disconnected from the workshop prescription.

The Scatter WG case-sheet revision history explicitly changed static temperature from 120°F to 100°F. Do not carry the 120°F value into this steady 2a case.

**AERO-A3 — DPW8 Static Deformation Working Group Test Case 2a(E): coupled CFD/FEM**

This is a distinct aeroelastic exercise, not the steady CFD 2a case above.

- Start from the unloaded (jig / wind-off) configuration and grid.
- Published point: Mach 0.85; Reynolds number 5.0 million (LoQ); dynamic pressure 1,384 psf; target lift coefficient 0.5000 ± 0.0001 (angle of attack approximately 2.75°).
- Use the separate `DPW8/Static_Deformation/Test_Case_2` grid family and the committee-supplied NASA CRM FEM model.
- Bind the unloaded geometry, rigid pre-deformed geometry, elastically deformed geometry, FEM model, CFD model, transfer operators, loads, constraints, span stations, displacements, residuals and reference measurements in one reproducible manifest.
- Preserve deformed and undeformed geometries as distinct configuration identities.
- Do not claim aeroelastic validation without the FEM validation data, matching measurement references, uncertainty and demonstrated model applicability.

**AERO-A4 — DPW8 Static Deformation Working Group Test Case 2b(E): elastic FSI alpha sweep**

Treat 2b(E) as a separate coupled analysis. Freeze the working-group's alpha-sweep conditions, solver iteration/communication protocol, structural model, mesh, transfer mapping and convergence criteria from its official case definition before starting.

**AERO-A5 — DPW8 Buffet and ONERA OAT15a**

- Buffet and ONERA OAT15a are distinct validation families, not extra cruise-drag points.
- Preserve time step, sampling, transition/turbulence assumptions, spectral estimator, probe locations and observation windows.
- Compare pressure spectra and unsteady observables only where official data definitions and uncertainty are available.
- Keep AIAA high-lift workshop cases in their own benchmark family; do not mix them into cruise-drag scoring.

## 3. Manufacturing quality and metrology

### Quality Information Framework (QIF)

ISO 23952:2020 defines the Quality Information Framework information model. ISO’s catalogue states that this edition was reviewed and confirmed in 2026 and remains current. DMSC lists ANSI QIF 3.0 and describes QIF as an interoperable XML framework for quality and metrology information across product lifecycle and manufacturing quality workflows.

Aero-commons should:
- map QIF measurement plans/results and resource identities into the lifecycle envelope;
- keep the original QIF instance file and its content digest;
- preserve characteristic identifiers, units, datum/reference frames, tolerances, result state and uncertainty;
- avoid flattening a QIF document into generic key/value JSON that loses its controlled semantics.

The ISO standard text itself is a paid publication. Public implementer schemas and tools are available from DMSC. Confirm redistribution rights separately for schemas, examples, and any third-party proprietary extensions.

## 4. Prognostics and maintenance datasets

### NASA C-MAPSS

NASA describes C-MAPSS output as high-fidelity system-level **simulation** data for nominal and faulted turbofan degradation. NASA’s data portal currently states that the C-MAPSS and C-MAPSS40K simulator software packages are unavailable for download while an internal availability review is underway. The portal also reports that the dataset has no explicit licence specified.

Use the publicly available C-MAPSS-derived data only as a clearly labelled simulation-based prognostics benchmark after auditing the exact files, source, rights, and provenance. Do not claim:
- physical engine validation;
- airline-fleet transfer;
- an approved inspection or overhaul interval;
- aircraft airworthiness or maintenance-release evidence.

AERO-MRO must report unit/engine-level splits, run-to-failure leakage controls, operating-condition stratification, prediction calibration, false alerts, missed failures, and lead time. Windows from the same engine trajectory must not leak between training and test sets.

## 5. Standards and regulatory references

| Reference | Current finding in this snapshot | Intended use |
|---|---|---|
| ISO 10303-242:2025 (STEP AP242, Edition 4) | Published 2025-08; scope includes aerospace parts/assemblies, configuration/product breakdowns, process planning, geometry, GD&T, inspection results, additive-build information and requirements V&V | Managed model-based 3D engineering, long-term product data and PMI exchange |
| ISO 23952:2020 / QIF | ISO catalogue says reviewed and confirmed in 2026; remains current | Quality, metrology, inspection plans/results and measurement-resource context |
| ATA Spec 2000 / iSpec 2200 | Licensed industry standards; edition and chapter applicability must be checked against programme access | Maintenance and engineering information exchange |
| S1000D | Version and business-rule applicability must be checked with the official issue and project CSDB | Structured technical publications |
| FAA 14 CFR Part 23 / ASTM F3264-25 | FAA's 2026-11-18 notice accepts only the ASTM revisions referenced in F3264-25, with FAA-identified changes, as MOC for Part 23 amendments 23-64 and 23-65; F2490-20 is listed for electrical-load and power-source-capacity analysis | Project-specific normal-category airplane certification planning; power-source analysis profile |
| FAA 14 CFR Parts 43 and 145 | 2026 CFR §§43.9, 43.11 and 145.219 define distinct maintenance/inspection entries and repair-station recordkeeping obligations | Maintenance records, approval/inspection entries and jurisdiction-scoped retention |
| EASA CS-23 and AMC/GM | CS-23 Amendment 6 and AMC/GM Issue 5 published 2026-05, following ED Decision 2026/003/R | European normal-category aeroplane certification planning |

The FAA notice specifically lists ASTM F2490-20, "Standard Guide for Aircraft Electrical Load and Power Source Capacity Analysis", among the standards referenced by F3264-25. The notice requires replacing "should" with "must" for regulatory compliance, changes cited regulatory references, changes a criticality-based worst-case assumption, and adds lithium-ion battery data to a figure. This is a useful requirement source for AIRROAD / AC-ENE evidence fields, but the accepted MOC scope is limited to the cited Part 23 amendments and the FAA's listed changes; it is not a generic approval for every aircraft or energy-storage architecture.

The newest industry standard is not automatically an authority-accepted means of compliance. FAA acceptance of ASTM F3264-25 is scoped to the regulation revisions identified in its notice and includes changes. EASA CS-23 Amendment 6 and AMC/GM Issue 5 apply within their jurisdiction and scope. Novel, powered-lift, unmanned or otherwise out-of-scope designs may require a different certification basis and proposed/accepted means of compliance.

Aero-commons should implement a **standards and authority applicability registry**, not a hard-coded "latest standard" flag. Each applicability record should carry jurisdiction, product category, regulation/standard identifier and revision, authority decision/effective date, accepted scope, modifications/exceptions, project certification basis, source URI/digest, and the organisation/role responsible for applicability determination.

For U.S. maintenance, preserve the distinction between work records (§43.9), inspection records (§43.11), and repair-station recordkeeping (§145.219). The §145.219 two-year minimum is not a universal lifecycle-retention rule. Retention policy must remain jurisdiction-, operation- and organisation-specific.

## 6. Licensing and public-data ingestion policy

Before copying any external data, tool binary, schema, CAD geometry or paper supplement into a Luminous repository:
1. identify the authoritative source and version;
2. record the exact licence or terms of access;
3. record whether redistribution, derivative works and commercial use are permitted;
4. compute and store the content digest;
5. retain attribution and any required notices;
6. preserve the unmodified original separately from transformed/cleaned derivatives;
7. document exclusions, missingness, unit transformations and data lineage.

A public URL, a public Git repository, or a downloadable dataset does not itself establish redistribution rights.

## 7. Source register

- OpenVSP 3.57.0 announcement (2026-11-22): https://openvsp.org/blogs/announcements/2026/11/22/openvsp-3-57-0-released
- SU2 official downloads and licence statement: https://su2code.github.io/download.html
- SU2 v8.6.0 release (2026-10-30): https://github.com/su2code/SU2/releases/tag/v8.6.0
- OpenMDAO v3.46.0 release (2026-12-16): https://github.com/OpenMDAO/OpenMDAO/releases/tag/3.46.0
- OpenMDAO documentation: https://openmdao.org/docs/
- NASA Langley DPW8 grids and directory: https://dpw.larc.nasa.gov/DPW8/
- Main Drag Prediction Workshop site and experimental-data summary: https://www.aiaa-dpw.org/
- DPW8 test-case overview and verification ladder: https://www.aiaa-dpw.org/TestCases/overview.html
- DPW8 detailed test cases and working-group case definitions: https://www.aiaa-dpw.org/TestCases/testcases.html
- DPW8 Scatter WG Test Case 2a current case sheet (v3; static temperature corrected to 100°F): https://www.aiaa-dpw.org/WorkingGroups/Group1/TestCases/scatter-case2a-v1.pdf
- DPW8 Static Deformation 2a(E)/2b(E) case sheet (separate FSI operating point): https://www.aiaa-dpw.org/WorkingGroups/Group2/TestCases/staticdeformation-case2aE-2bE-v1.pdf
- DPW8 Test Case 2a static-deformation working-group case description: https://www.aiaa-dpw.org/presentations/workshop2026/202-Rider-TestCases-StaticDeformation.pdf
- AIAA CFD High-Lift Prediction Workshop: https://www.nasa.gov/reference/aiaa-cfd-high-lift-prediction-workshop/
- DMSC QIF: https://qifstandards.org/
- ISO 23952:2020 status: https://www.iso.org/standard/77461.html
- ISO 10303-242:2025 / STEP AP242 Edition 4: https://www.iso.org/standard/84300.html
- FAA 2026 Accepted Means of Compliance notice for ASTM F3264-25, Federal Register 91 FR 74070 (2026-11-18): https://www.federalregister.gov/documents/2026/11/18/2026-23525/accepted-means-of-compliance-airworthiness-standards-normal-category-airplanes
- EASA ED Decision 2026/003/R, CS-23 Amendment 6 and AMC/GM Issue 5: https://www.easa.europa.eu/en/document-library/agency-decisions/ed-decision-2026003r
- EASA Easy Access Rules CS-23 Amendment 6, AMC/GM Issue 5 (2026-05-19): https://www.easa.europa.eu/en/document-library/easy-access-rules/easy-access-rules-normal-category-aeroplanes-cs-23
- 2026 CFR §43.9 maintenance record entries: https://www.govinfo.gov/content/pkg/CFR-2026-title14-vol1/xhtml/CFR-2026-title14-vol1-sec43-9.html
- 2026 CFR §43.11 inspection record entries: https://www.govinfo.gov/content/pkg/CFR-2026-title14-vol1/xhtml/CFR-2026-title14-vol1-sec43-11.html
- 2026 CFR §145.219 repair-station recordkeeping: https://www.govinfo.gov/content/pkg/CFR-2026-title14-vol3/xhtml/CFR-2026-title14-vol3-sec145-219.html
- NASA C-MAPSS data portal: https://data.nasa.gov/dataset/c-mapss-aircraft-engine-simulator-data
- NASA PCoE Prognostics Data Repository: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
- RFC 8785 JSON Canonicalization Scheme: https://www.rfc-editor.org/rfc/rfc8785
- Rust `reallyme-codec-jcs` 0.4.9: https://docs.rs/reallyme-codec-jcs/0.4.9/codec_jcs/
- Rust `jsonschema` 0.66.1: https://docs.rs/jsonschema/0.66.1/jsonschema/

## 8. Benchmark freeze checklist

Before publishing any Aero-commons result:
- [ ] Source/dataset version and digest pinned.
- [ ] Licence and redistribution permission reviewed.
- [ ] Case configuration and assumptions frozen.
- [ ] Toolchain, compiler, solver, mesh and settings pinned.
- [ ] Reference uncertainty and admissible comparison method recorded.
- [ ] Training/test split grouped by physical unit/campaign where required.
- [ ] Negative controls and known-answer fixtures included.
- [ ] Failed, incomplete, and non-converged attempts preserved.
- [ ] Result claim ceiling and applicability domain stated.
- [ ] No queued, skipped, or unexecuted item presented as a pass.
