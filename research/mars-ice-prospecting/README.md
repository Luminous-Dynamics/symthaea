# Mars Ice Prospecting / Value-of-Information Benchmark v0.1

**Status:** synthetic-only research protocol and contract audit. No real site, deposit, resource quantity, or extraction capability is asserted.

## Research problem

A probabilistic orbital ice map is a prior for reconnaissance, not a resource reserve. The benchmark asks which next survey action most reduces the risk of choosing the wrong resource-development path, after charging all relevant campaign costs. Its primary object is the **prospecting decision**, not the map or the robot's raw measurement count.

The 2026 probabilistic Mars ice mapping paper combines thermal, radar, neutron and geomorphic data, introduces uncertainty estimates, and explains that depth and abundance remain poorly constrained in important regions and intervals. That creates a decision problem: a high posterior probability is not enough where uncertainty in depth, access, extractability or product quality could reverse the decision.

## Scope and non-goals

This is a thin Mars-specific adapter. It does not implement:

- an ice-distribution or geological-reserve model;
- radar, neutron, thermal, SLAM, GIS or sensor-fusion solvers;
- a drill, excavator, sample-return system or robot controller;
- an extraction chemistry/process simulator;
- planetary-protection policy or actuation authority.

Consume the relevant existing owners: Symthaea CAVE-SURVEY (#10822) for active sensing and exploration; ROB-BENCHMARK-VALIDITY (#11775) for evaluation validity; Sol-Atlas evidence layers (#450) and Mars regional triage (#1024); Symtropy resource-to-product (#1803), energy-to-service (#1840), no-resupply continuity (#3254), ECLSS supportability (#4298), and Mars mission/repair gates (#8164/#8172).

## Evidence ladder

A claim may only advance when new, scope-matched evidence is present:

1. `remote_indication`: orbital remote observation supports a prospecting hypothesis.
2. `in_situ_characterization`: calibrated, independent in-situ/sample evidence supports a local material/depth claim.
3. `spatial_continuity`: independently supported spatial/depth model with declared coverage and uncertainty.
4. `accessible_feedstock`: access/overburden/geotechnical evidence supports the specific proposed extraction method.
5. `extraction_demonstrated`: representative feedstock has a measured extraction test and mass/energy balance.
6. `qualified_product`: independent product assay against a named specification.
7. `delivered_service`: measured delivery at the consumer boundary plus consumer acceptance.

Orbital indication is not ground truth; a sample is not a reserve; a reserve is not accessible feedstock; extraction is not product qualification; product qualification is not delivered service. The evidence audit requires exact scope and depth alignment, independent evidence at applicable transitions, calibration references for measured sample/product/delivery records, and a measurement reference for every required item.

`PASS` means only synthetic contract conformance. `FAIL` means a supplied contradictory observation. `DEFER` means required evidence, provenance, calibration, scope or independence is missing/inapplicable. It is not a probability estimate.

## Decision policies and comparability

Required deployable baselines:

- fixed-grid / stratified survey;
- posterior-mean or posterior-probability ranking;
- maximum-uncertainty sampling;
- greedy expected information gain;
- decision-value / expected-regret reduction;
- seeded random sampling.

A perfect-information oracle may be included as a diagnostic upper bound only. It must never be described as deployable or compared as a peer policy. All deployable policies must receive the same prior, candidate action set, policy-visible observations, budget, observation latency and blackout schedule.

The evaluator must keep hidden synthetic truth separate from the policy view. A simple probe must not recover hidden labels from action names, IDs, sequence order, file layout or leaked metadata.

## Campaign budget and preservation

The frozen manifest is an illustrative synthetic contract fixture: its tile IDs, candidate actions, costs and hidden labels are not Mars data or mission estimates. It exposes four explicit cost axes for this first contract slice: sols, robot-hours, energy (kWh), and returned sample mass (kg). A later version may add wear, consumables, communications, thermal exposure and quantified risk only when their units and evidence are declared. Missing cost is never zero. Candidate actions intersecting a preserve/no-contact zone, or with unknown preserve disposition, remain disabled. A missing preserve layer blocks contact.

## Metrics

Report separately:

- decision regret against the evaluator-only oracle;
- false resource-pilot nominations, false rejections, correct abstentions and decision coverage;
- calibration only when the input is probabilistic and independent truth exists;
- spatial/depth errors and coverage by interval/material class;
- decision-relevant information gain per sol, kWh, robot-hour and kg returned;
- complete campaign cost, remaining reserves and failed/blocked actions;
- sample/assay repeatability, independent campaign/site units and custody failures;
- preserve violations and unsafe contact as hard gates, never score terms;
- held-out transfer by spatial region, depth, sensor and source lineage.

Do not count repeated frames or colocated samples as independent campaigns. Preserve all failed, incomplete, timed-out, censored and blocked attempts in the denominator.

## Running the reference audit

From this directory:

```bash
python -m unittest -v
python - <<'PY'
import json
from audit import audit_campaign
with open('fixtures/mars_ice_prospecting_synthetic_v0_1.json', encoding='utf-8') as f:
    packet = json.load(f)
issues = audit_campaign(packet)
print(issues if issues else 'PASS: synthetic campaign contract only')
PY
```

The audit checks baseline presence, identical budgets, oracle separation, hidden-truth leakage, preserve clearance, valid depth intervals, source IDs and explicit action costs. The companion Draft 2020-12 schema is `schema.json`. The evidence-ladder evaluator is unit-tested with adversarial sample, scope, depth, calibration, independence, contradiction, product and consumer cases.

## External reference boundaries

- Courville et al. (2026), *Subsurface water ice mapping on Mars: A probabilistic approach*, Planetary Science Journal 7, 183, DOI `10.3847/PSJ/ae8904`: https://doi.org/10.3847/PSJ/ae8904
- NASA ISRU overview: https://www.nasa.gov/overview-in-situ-resource-utilization/
- NASA JSC ISRU development/testing: https://www.nasa.gov/reference/jsc-in-situ-resource-utilization/
- NASA MOXIE result: 122 g total O2 and best 12 g/h at 98% purity or better; this is a separate ambient-atmosphere process demonstration, not subsurface water evidence: https://science.nasa.gov/resource/the-sound-of-moxie-at-work-on-mars/

## Claim ceiling

A passing audit proves only that this synthetic manifest obeys the declared evaluation/evidence rules. It does not validate the upstream ice map, estimate any deposit, select a landing or worksite, qualify an excavation or extraction method, establish planetary-protection compliance, or authorize physical robot actions.
