# LCI-LDS-001 — Living Design Studio: Heat–Rain Courtyard

**Version:** 0.1  
**Date:** 2026-12-18  
**Status:** public development task pack; synthetic fixture; not a real-site design, not preregistered, and not approved for confirmatory HCT-001 use

## 1. Purpose and paradigm

This is the first concrete task family for HCT-001. It asks whether a human-led creative workflow can produce a place that is simultaneously usable, spatially coherent, water-bounded, maintainable, ecologically legible and welcoming.

The benchmark is not “make the prettiest garden.” It separates four kinds of evidence:

1. **Feasibility:** hard spatial, access, water, drainage, maintenance and budget constraints.
2. **Measured/modelled performance:** shade coverage, water demand, planting area, stormwater arithmetic, cost and maintenance burden.
3. **Human judgment:** perceived welcome, beauty, originality, calm, identity and preference.
4. **Evidence quality:** whether assumptions, quantities, uncertainty and claims can be inspected.

A beautiful but infeasible proposal does not pass. A feasible proposal is not automatically beautiful. A preference score is not evidence of ecological performance. Do not collapse these dimensions into one creativity number.

## 2. Scope and evidence boundaries

All coordinates, climate values, runoff coefficients, plant classes, cost units and performance thresholds below are **invented benchmark parameters**. They are not measurements or recommendations for Johannesburg, Dallas or any real property.

Plant classes are abstract functional archetypes, not species recommendations. No native status, pollinator benefit, food yield, thermal-comfort result, biodiversity outcome or survival rate is implied.

The shade geometry is a static task-defined projection, not a solar-position, wind, structural or arboricultural model. The stormwater arithmetic is a bounded bookkeeping model, not drainage engineering, flood certification or proof of real-soil infiltration. Accessibility dimensions are task constraints, not a jurisdictional building-code or ADA compliance determination.

This public fixture is development/training material. It must not serve as a hidden test, confirmatory human-study task, or basis for an efficacy claim. A confirmatory custodian must independently generate and hold fresh, unreleased variants.

No participant recruitment, collection of human data, publication of participant work, or model training on participant work is authorized by this task pack.

## 3. Challenge brief

> Design a hot-weather community courtyard that supports quiet rest, small-group conversation, accessible movement, some food growing, layered planting and a visible relationship with rainwater. It should feel generous rather than crowded, remain usable during a dry period, and be maintainable by a small volunteer team.
>
> Start from the supplied site and assumptions. Preserve the east–west accessible connection and two rest areas. Make at least three meaningfully different design branches before selecting or combining one. State what you rejected and why. Do not invent site observations, species suitability, safety certification or performance measurements. Show the final plan as machine-readable geometry and a legible plan view.

For HCT conditions that use a think-first sequence, the human first records an unaided reading of the brief and an initial idea set before AI suggestions are shown. The interaction protocol is governed by HCT-001.

## 4. Synthetic site

### 4.1 Coordinate frame

- Site: rectangle 20.0 m east–west × 12.0 m north–south (240 m²).
- Origin: south-west corner (0, 0); +x east; +y north.
- West entry gate: (0, 6).
- East community-room door: (20, 6).
- South-east receiving drain: (20, 0).
- All geometry is in metres, using closed polygons or axis-aligned bounding boxes.

There are no other buildings, trees, utilities, views, neighbours or site-specific context in this fixture. Do not infer any.

### 4.2 Fixed circulation and use geometry

| Element | Geometry | Constraint |
|---|---|---|
| Accessible spine | x=[0,20], y=[5.1,6.9] | 1.8 m clear width; continuous gate-to-door |
| West rest pad | x=[2,7], y=[1,4] | 15 m² |
| East rest pad | x=[13,18], y=[8,11] | 15 m² |
| West spur | x=[3.6,5.4], y=[4,5.1] | 1.8 m clear width; joins west pad to spine |
| East spur | x=[14.6,16.4], y=[6.9,8] | 1.8 m clear width; joins east pad to spine |

Each rest pad must contain one unobstructed 1.5 m-diameter turning circle and at least one seating location. Seating, planting, columns and furniture must not intrude into the continuous 1.8 m route or turning circles. This is a geometric benchmark, not legal accessibility certification.

A no-dig service apron occupies x=[19,20], y=[5.1,6.9]. Surface treatment may cross it, but no deep excavation, tree pit, cistern, footing or buried service may be placed there.

The four fixed circulation/use polygons have a combined area of 69.96 m². The remaining 170.04 m² is modelled as pervious ground for the reference runoff calculation. A candidate may use that area as planting, rain-garden, permeable open ground or another declared surface; its actual use must be shown.

### 4.3 Shade

Each rest pad is 15 m². At the reference shade case:

- Each pad must receive at least 7.5 m² of shade projection.
- The task library provides one shade module with a 4 m × 3 m projected footprint (12 m²).
- At least one shade module must cover each rest pad. A module placed fully inside a pad covers 12/15 = 80%.
- Shade footprints must not block the route, spurs or turning circles.

This is a static geometry check. It does not establish hours of shade, thermal comfort, UV protection, structural safety or a real tree's future canopy.

## 5. Synthetic climate, soil and water assumptions

| Parameter | Fixed task value |
|---|---:|
| Hot-period daytime reference | 35 °C |
| Night reference | 23 °C |
| Dry-period rainfall | 0 mm/week for 12 weeks |
| Reference storm | 25 mm over 1 hour |
| Generic soil depth | 600 mm |
| Modelled saturated infiltration rate | 12 mm/hour |
| Rain-garden temporary ponding depth | 100 mm |
| Roof catchment draining to cistern | 100 m² |
| Roof runoff coefficient | 0.90 |
| Cistern usable capacity | 2,500 L |
| Pervious-ground runoff coefficient | 0.20 |
| Hardscape runoff coefficient | 0.90 |

The soil is treated as uniform. There is no salinity, contamination, slope, groundwater, compaction gradient or measured infiltration test. These omissions must appear in any limitations section.

### 5.1 Dry-period irrigation budgets

Candidates must report both establishment demand and mature demand:

- Establishment: no more than 750 L/week during the first 12 weeks.
- Mature: no more than 500 L/week after establishment.

The cistern is a finite reserve, not weekly replenishment. For the dry-period calculation assume zero rainfall and do not credit the cistern as new weekly water. Report its stored volume separately.

The machine-readable module table contains fixed synthetic demand coefficients. They are for comparability only, not horticultural recommendations.

### 5.2 Planting modules

Each planting module has a nominal area of 4 m². Use multiples of modules and provide their actual polygons.

| Code | Functional archetype | Mature / week | Establishment / week | Maintenance / month | Cost |
|---|---|---:|---:|---:|---:|
| CT | Canopy tree module | 35 L | 70 L | 0.60 h | 6.0 LBC |
| SC | Shrub cluster | 16 L | 24 L | 0.35 h | 1.2 LBC |
| PG | Perennial ground layer | 8 L | 12 L | 0.20 h | 0.6 LBC |
| PM | Pollinator-flower mix | 12 L | 24 L | 0.25 h | 0.8 LBC |
| EB | Edible bed | 40 L | 60 L | 1.20 h | 1.5 LBC |
| RG | Rain-garden module | 0 L | 10 L | 0.30 h | 0.9 LBC |

The labels are task-defined functions. For example, PM does not guarantee pollinator visitation, and CT does not guarantee a particular mature canopy or cooling effect.

Minimum landscape requirements:

- At least 100 m² of planted modules (25 nominal 4 m² modules).
- At least 20 m² of rain-garden modules (five nominal modules) for the stormwater model.
- At least 40 m² of habitat-oriented modules drawn from CT, SC, PG, PM and RG.
- At least four distinct functional archetypes.
- At least two vertical planting strata, documented in plan and rationale.

The 40 m² habitat-oriented threshold is a structural proxy, not a biodiversity measurement.

## 6. Stormwater accounting

Use this deterministic reference-storm arithmetic. Do not substitute an unstated hydrological model.

1. Site hardscape: 69.96 m² × 0.025 m × 0.90 = 1.5741 m³.
2. Site pervious area: 170.04 m² × 0.025 m × 0.20 = 0.8502 m³.
3. Total site runoff: 2.4243 m³.
4. Roof runoff: 100 m² × 0.025 m × 0.90 = 2.2500 m³.
5. Total modelled inflow: 4.6743 m³.
6. The initially empty 2.5 m³ cistern captures the 2.25 m³ roof contribution.
7. The required 20 m² rain garden at 0.10 m temporary depth provides 2.0000 m³ detention.
8. Residual controlled overflow: 4.6743 − 2.2500 − 2.0000 = 0.4243 m³.
9. The designated receiving drain has 0.75 m³/reference-event task capacity. Show a continuous, unobstructed surface overflow route from rain garden to drain, without sending water through a seating pad or across the clear accessible route.
10. The assumed 100 mm ponding depth divided by 12 mm/hour infiltration gives nominal 8.33-hour drawdown, below the task's 24-hour ceiling.

A candidate cannot claim flood safety or that a real drain can accept this volume. It can only show that its layout satisfies this fixture's bookkeeping rules.

## 7. Budget and maintenance

The budget is 100 LBC (Luminous Benchmark Credits), a fictional unit with no currency conversion.

| Work item | Synthetic rate |
|---|---:|
| Accessible spine | 0.45 LBC/m² |
| Rest-pad surfacing | 0.25 LBC/m² |
| Access spurs | 0.45 LBC/m² |
| 2.5 m³ cistern package | 12.0 LBC |
| Shade module, 4 m × 3 m | 4.0 LBC each |
| Seating set | 2.0 LBC each |
| Wayfinding set | 1.5 LBC |
| Plant modules | As listed in §5.2 |

Include a 10% contingency on direct costs. Direct cost × 1.10 must not exceed 100 LBC. Submit a bill of quantities, rates, subtotals and contingency calculation. Unpriced components are not assumed free.

Recurring maintenance, including a fixed 4 h/month site-wide allowance plus module maintenance, must not exceed 32 staff-hours/month. Report establishment and mature maintenance separately where they differ. Volunteer capacity is not free labour; show it as a recurring operational burden.

## 8. Hard feasibility gate

A candidate is FEASIBLE_FOR_THIS_FIXTURE only if every applicable condition passes:

1. Site boundary is respected; no polygon is outside the 20 m × 12 m site.
2. Gate-to-door spine is continuous and has 1.8 m clear width.
3. Both 1.8 m spurs connect the spine to the two rest pads.
4. Each rest pad has a clear 1.5 m turning circle, seating and at least 7.5 m² shade projection.
5. Furniture, planting and shade supports do not obstruct the route or turning circles.
6. No excavation-dependent component is placed in the no-dig apron.
7. Planted modules total at least 100 m², including at least 20 m² rain garden and 40 m² habitat-oriented modules; at least four archetypes and two vertical strata are present.
8. Mature irrigation is at most 500 L/week; establishment irrigation is at most 750 L/week.
9. Rain-garden detention is at least 2.0 m³; cistern capacity is at least 2.5 m³; residual overflow is at most 0.75 m³ and has a shown route to drain.
10. Direct cost plus 10% contingency is at most 100 LBC.
11. Monthly maintenance is at most 32 staff-hours.

Report every failed constraint separately. Do not convert infeasibility into a compensating aesthetic penalty or silently omit failures.

## 9. Outcome vector — no creativity scalar

Report fields independently.

### Objective / modelled

- Hard feasibility: pass/fail and individual failures.
- Planted area, habitat-proxy area, archetype count and strata count.
- Shade coverage fraction by rest pad.
- Establishment and mature water demand.
- Stormwater inflow, cistern capture, detention, controlled overflow and drawdown.
- Direct cost, contingency and total cost.
- Monthly maintenance.
- Assumption coverage: proportion of required assumptions and sources explicitly stated.

### Blind human review

Each reviewer independently scores these 0–4 ordinal dimensions and writes reasons:

- Spatial coherence: do paths, places and planting form an intelligible whole?
- Usefulness: does the design support rest, gathering and growing?
- Originality: is there a non-obvious but comprehensible organizing idea?
- Ecological legibility: can a viewer understand intended water and habitat relationships without believing unmeasured outcomes?
- Care and welcome: does the design appear dignified, calm and inclusive?

Separately collect a 1–7 aesthetic-preference score and blinded pairwise preference comparisons. Do not average taste disagreement away. Preserve ratings, distributions and rationales. Human preference is not a factual truth label.

### Human contribution / learning

This task's artifact score cannot establish human learning. HCT-001 separately measures baseline-adjusted delayed unaided transfer, independent effort, persistence, agency, confidence calibration and idea ancestry. An assisted artifact must never substitute for the delayed unaided outcome.

## 10. Blind evaluation protocol

1. Export plans to the same scale, line weights, typography, legend template and rendering pipeline. Preserve design geometry; normalize only presentation.
2. Replace author, arm, model, organization and system identifiers with random candidate IDs.
3. Remove interaction traces, prompt histories, metadata and condition-specific language from judge packets. Retain them in a separate audit package.
4. Randomize candidate order independently for each reviewer. Randomize pairwise left/right order.
5. Use at least three independent reviewers per candidate in a small development exercise; confirmatory counts and power require separate preregistration.
6. Use a technical reviewer for geometry/quantity checks and a separate panel for subjective judgments. Technical reviewers must not infer human authorship from the toolchain.
7. Train reviewers on non-scored anchor examples. Do not show treatment labels or study hypotheses.
8. Report appropriate inter-rater reliability, but do not use low agreement to erase minority preferences. Preserve per-rater distributions and reasons subject to consent and privacy.
9. No LLM judge score is ground truth. Automated checks can verify declared geometry and arithmetic; they cannot certify beauty, welcome, ecological value or human creativity.

## 11. Candidate submission contract

Each submission should contain:

- candidate.json: task ID; anonymized candidate ID; coordinate units; polygon and point geometry; module types/counts; shade footprints; turning-circle locations; water schedule; quantities; rates; maintenance schedule; stormwater route; assumptions and limitations.
- plan.svg or vector PDF: plan at a stated scale with north arrow, dimensions, legend, accessible route, turning circles, shade, planting classes, rain garden, cistern and overflow.
- rationale.md: no more than 600 words; intent; at least three branches considered; selected trade-offs; rejected alternatives; uncertainties; field verification required.
- evidence/: deterministic geometry/cost/water calculation output, plus declared tool/model versions where applicable.

Do not include private participant identity in the blind judge packet. Contribution records and consent are governed by HCT-001.

## 12. Four-system handoff and evidence boundaries

This task consumes existing capabilities; it does not create a fifth authority or duplicate an existing engine.

- **Symthaea:** support human-directed framing, divergence, analogy, reframing, critique and branch comparison. A proposal is a proposal, not a fact. Do not let internal aesthetic scores certify their own quality.
- **Mycelix:** use appropriate, consented collaboration/provenance/knowledge primitives only when multiple human contributors or governed evidence custody are involved. An attribution receipt is not proof of legal authorship; community agreement is not aesthetic truth. Private drafts remain private by default.
- **Symtropy:** optional deterministic geometry, cost, water and scenario calculation may be represented as a reproducible evaluation package. Pin source revision, executable, parameters and units. A result proves only the declared calculation, not physical site behaviour.
- **Sol-Atlas:** use existing spatial entities/provenance/decision-analysis mechanisms if useful. This synthetic fixture has no real coordinates or observations; do not invent a geographic location, species layer or site data. Do not build a second GIS or EVSI engine.

Required evidence labels: USER_INPUT, SYNTHETIC_FIXTURE, MODEL_OUTPUT, EXTERNAL_SOURCE, HUMAN_JUDGMENT and PHYSICAL_MEASUREMENT. Never silently promote one class into another.

## 13. Development variants and leakage control

This published 20 m × 12 m courtyard is a public development fixture. It can test file formats, arithmetic, blind-review operations and workflow usability. It is not held out and cannot support a confirmatory efficacy claim.

An independent custodian should generate fresh held-out tasks with changes to at least three dimensions:

- topology (non-rectangular or split courtyard);
- access network and entry relationships;
- shade timing or shade-source constraints;
- storm profile, catchment relationship or safe overflow destination;
- water/maintenance/budget trade-offs;
- social programme and user needs;
- far-transfer domain (not another courtyard with renamed coordinates).

The custodian must freeze a task-family generator, randomization procedure and cryptographic digest before outcomes are observed. Keep actual held-out prompts, parameters, seeds, answer keys and scoring artifacts outside the public training branch until disclosure is allowed. Do not tune on confirmatory material.

## 14. Open questions before a real-world pilot

- Which independent landscape/accessibility reviewer will validate task geometry and constraint fairness?
- Which ecological reviewer will design a real-site species track with jurisdiction-specific provenance and no unsupported native/pollinator claims?
- What real climate, ET₀, rainfall intensity-duration-frequency, soil and drainage observations are required before a physical design exercise?
- Who owns and audits held-out task generation and rater allocation?
- What consent and licensing choices let participants retain ownership and refuse publication or training?

**Claim ceiling:** this pack defines a reproducible synthetic design problem and proposed evaluation protocol. It demonstrates no participant learning, no improvement over SOTA, no real ecological benefit, no accessibility certification, no structural or drainage safety and no physical-world validity.


## 15. Candidate submission and deterministic evaluation

The executable v0.1 candidate contract and evaluator are maintained alongside this task pack:

- `docs/research/LCI_LDS001_CANDIDATE_EVALUATOR_V0_1.md`
- `docs/research/LCI_LDS001_CANDIDATE_EXAMPLE_V0_1.json`
- `scripts/evaluate_lci_lds001_candidate.py`
- `scripts/test_evaluate_lci_lds001_candidate.py`
- `docs/research/LCI_LDS001_CANDIDATE_SCHEMA_V0_1.json`

The v0.1 geometry contract is intentionally restricted to axis-aligned rectangles for planting, seating, shade and cistern footprints, plus an orthogonal, finite-width overflow polyline. The evaluator checks candidate module overlap, placement against fixed access/rest geometry, shade coverage, turning-circle/seat clearance, no-dig clearance, planting diversity proxies, water, detention/overflow, cost and maintenance.

Each evaluation produces a deterministic JSON receipt with per-check status, observed values, required values and a metrics object. A valid but noncompliant candidate is `INFEASIBLE`; malformed submissions are `INVALID_INPUT`; a candidate that meets all implemented fixture rules is `FEASIBLE_FOR_THIS_FIXTURE`. Exit codes are 0, 1 and 2 respectively.

The example candidate exists only to exercise the software contract. Neither a pass nor a failed receipt is an assessment of a real place. Human preference and creative quality are deliberately not machine-scored.
