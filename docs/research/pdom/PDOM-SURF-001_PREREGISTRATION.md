# PDOM-SURF-001 — preregistration template for polymer surface preparation

**Version:** 0.4 draft. Planning only; does not authorize equipment operation or physical qualification.

## Decision question

For **[named polymer grade/supplier/lot family]** used in **[specified adhesive, coating, printing or lamination application]**, does the candidate plasma surface-preparation process improve **[application-relevant downstream endpoint]** after **[service-relevant aging]** versus untreated material and the strongest feasible incumbent, without violating surface-integrity, safety, throughput or cost limits?

Do not substitute “surface activation” or “lower contact angle” for the application's actual failure mode.

## Freeze before confirmatory testing

| Field | Required entry |
|---|---|
| Substrate | Polymer, grade, additives/fillers, thickness, finish, supplier and lot IDs |
| Application | Adhesive/coating/ink/laminate formulation revision and joint/coating geometry |
| Comparator | Untreated and strongest feasible incumbent (corona, flame, primer, abrasion or current process) |
| Plasma process | Manufacturer/model, head/nozzle/electrode, revision, gas identity/purity, calibration and recipe revision |
| Geometry/path | Fixture, orientation, target path, standoff, traverse speed and overlap as measured |
| Environment | Temperature, humidity and conditioning history |
| Primary endpoint | Application-relevant bond, peel, coating durability, leak or other functional metric |
| Aging | Service-relevant time/temperature/humidity/fluid/UV condition, justified by application owner |
| Practical margin | Minimum practically important improvement or non-inferiority margin, fixed before holdout |
| Integrity limits | Barrier, tensile/flexibility, thickness, chemistry, discoloration, warpage and defects as relevant |
| Independent unit | Independent treatment run/material lot/bonded assembly as appropriate; subsamples are not independent runs |
| Analysis | Frozen model, clusters, multiplicity and missing-data rules |

## Arms and execution

At minimum: (1) untreated baseline; (2) incumbent process; (3) one frozen plasma process. Optional mechanistic or combined arms must be declared exploratory or included with multiplicity control.

Use matched material lots, downstream formulation batches, geometry and conditioning. Block/randomize by lot, day, operator or bonding batch as appropriate. Randomize specimen positions and measurement order. Blind endpoint assessors where feasible.

Use two stages. **Feasibility** estimates process stability, assay range, aging behavior and variance; it is not confirmatory evidence. **Confirmatory** freezes recipe, lots/runs, endpoint, margin, sample size, exclusions, analysis and raw-data hashes before outcomes are accessed.

## Endpoints

Choose one primary endpoint based on the actual application failure mode (e.g. tensile/lap-shear, peel, coating durability, leak rate or electrical contact stability). Record units, method/standard revision, specimen dimensions, conditioning, loading rate, calibration and failure-mode coding.

Secondary endpoints may include:
- Contact angle and surface free energy with probe liquid, time since treatment, droplet volume and measurement locations.
- XPS/surface chemistry, roughness/morphology, microscopy and failure-mode location.
- Performance before/after aging and a prespecified retention metric.
- Barrier properties (oxygen/water-vapour permeability) for films.
- Mechanical/chemical integrity, discoloration, dimensional stability, embrittlement and defects.
- Energy per accepted part/area, throughput, gas/consumables, scrap, maintenance and cost.

Contact angle is diagnostic, not a substitute for the primary endpoint. ISO 2409 is a coating cross-cut classification/resistance-to-separation test; ISO explicitly says it is not a measurement of adhesion. Select quantitative methods with the qualified test lab where quantitative adhesion is needed.

## Aging and transfer

Choose aging from the real service environment; state why it is representative. Record elapsed times from treatment to bonding/application, conditioning and measurement. Do not assume one accelerated-aging condition predicts all field life.

A separate transfer challenge should hold out one prespecified change: supplier lot, site, reactor/head, operator group or downstream formulation. Keep claims within the tested envelope.

## Sample size and analysis

No universal sample count applies. Use feasibility estimates of variance and cluster correlation to size the confirmatory study for the frozen practical margin, desired power/precision, multiplicity, attrition and cluster design effect.

A statistician should finalize:
- Continuous primary endpoint: mixed-effects model with treatment fixed and material-lot/run/day/bonding-batch structure represented appropriately.
- Binary failure: binomial or beta-binomial mixed model where justified.
- Report raw distributions, blocked contrasts, effect size, 95% CI, between-lot variation, missingness and deviations.
- Do not treat multiple specimens from one treated panel as independent process replicates.
- Retain valid poor outcomes; exclude only predeclared invalid specimens/instrument failures and log all omissions.

## Non-compensatory gates

Better bond performance does not override unacceptable barrier loss, embrittlement, substrate damage, toxic emissions, residual chemistry, dimensional instability, unsafe operation or unacceptable waste. Agree application-specific limits before testing.

## Evidence bundle

Link process passport, exact equipment/recipe/calibration, material certificates and lot genealogy, raw treatment trace and energy-meter calibration, environmental/conditioning records, raw endpoint files, method and instrument calibration, raw spectra/images, analysis code/hash, preregistration, deviations/exclusions, raw-file hashes and explicit claim exclusions.

## Decision

Predeclare superiority, non-inferiority or feasibility. Success requires the statistical rule and practical margin **and** every integrity/safety gate. A nonsignificant difference is not proof of equivalence.
