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

**AERO-A2 — first DPW8 NASA CRM wing/body cruise case**
- Candidate: DPW8 Test Case 2a, NASA CRM wing/body cruise, steady CFD verification.
- Published case point: Mach 0.85, Reynolds number 5.0 million, angle of attack 2.50 degrees; dynamic pressure and the committee-supplied deformed-wing geometry must be taken from the original case definition, not re-created from rounded prose.
- The workshop material points to the DPW8 Scatter / Test_Case_2 grid family and identifies a NASA CRM geometry including deformed-wing condition.
- Import the exact public geometry and grid files; audit each file, source, licence/access terms, units, coordinate system, configuration and digest before running.
- Run SU2 and at least one independent formulation or code path on matched conditions.
- Compare forces, moments, spanwise pressure distributions, convergence histories, grid sensitivity and solver/model spread.
- Distinguish code verification, iterative convergence, grid convergence, model-form uncertainty, and comparison to experiment.
- Use the workshop's own case definitions and submission rules rather than inventing a convenient subset after seeing results.

**AERO-A3 — static deformation / aeroelastic coupling**
- Use the DPW8 Static Deformation case family to test geometry/configuration coupling and deformed-shape effects.
- Bind aerodynamic and structural model revisions, transfer operators, loads, constraints and deformed geometry to one campaign manifest.
- Do not claim aeroelastic validation without the correct reference deformation data, structural model applicability and experimental uncertainty.

**AERO-A4 — buffet and ONERA OAT15A**
- Treat buffet and ONERA OAT15A as distinct validation families, not as another cruise-drag point.
- Preserve unsteady time step, sampling, transition/turbulence assumptions, spectral estimator, probe locations and observation windows.
- Compare pressure spectra and relevant unsteady observables only where the official data definitions and uncertainty are available.

**AERO-A5 — high-lift**
- Continue to use the AIAA CFD High-Lift Prediction Workshop reference cases as a separate track.
- High-lift data are not interchangeable with DPW8 cruise or buffet cases.

### What counts as an acceptable comparison?

For each selected case, freeze:
- exact geometry and reference configuration;
- Mach, Reynolds, angle of attack, reference dimensions and atmospheric conditions;
- transition and turbulence model;
- mesh topology, refinement strategy, y-plus/near-wall treatment and quality metrics;
- solver release, discretisation, limiter, CFL schedule, stopping criterion and residual history;
- experimental reference files, processing method, calibration and uncertainty;
- all exclusions and non-converged runs.

No universal drag-error threshold is declared. Acceptance thresholds must be pre-registered per case and be consistent with the reference uncertainty and the workshop protocol. A single coefficient error is not a complete CFD validation result.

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
| ISO 23952:2020 / QIF | ISO catalogue says reviewed and confirmed in 2026; remains current | Quality, metrology, inspection plans/results |
| STEP AP242 | Continue using the applicable controlled edition and conformance tools | Product geometry, assemblies and PMI exchange |
| ATA Spec 2000 / iSpec 2200 | Licensed industry standards; edition and chapter applicability must be checked against the programme's access | Maintenance and engineering information exchange |
| S1000D | Version and business-rule applicability must be checked with the official issue and project CSDB | Structured technical publications |
| 14 CFR Part 23 / Part 145 | Applicable U.S. regulatory requirements depend on aircraft category, operation, organisation and approved scope | Certification, production/maintenance organisation applicability |
| EASA CS-23 and AMC/GM | Check the applicable amendment and means-of-compliance status for the aircraft/project | European normal-category aeroplane certification |

The newest industry standard is not necessarily an authority-accepted means of compliance. Capture the applicable certification basis, amendment, means of compliance, authority decisions and approved deviations as controlled project-specific records.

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
- DPW8 Test Case 2a static-deformation working-group case description: https://www.aiaa-dpw.org/presentations/workshop2026/202-Rider-TestCases-StaticDeformation.pdf
- AIAA CFD High-Lift Prediction Workshop: https://www.nasa.gov/reference/aiaa-cfd-high-lift-prediction-workshop/
- DMSC QIF: https://qifstandards.org/
- ISO 23952:2020 status: https://www.iso.org/standard/77461.html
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
