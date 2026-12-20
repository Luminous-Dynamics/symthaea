# AquaFabric — Evidence-Constrained Water Decision Support v0.1

**Status:** research architecture and benchmark protocol; no autonomous operational authority  
**Date:** 2026-12-20  
**Owner:** Symthaea decision support, option exploration and value-of-information planning  
**Programme:** Sol-Atlas AquaFabric Africa #1049  
**Claim ceiling:** This profile defines bounded decision-support semantics. It does not establish an optimal real-world project, validate a hydrological model, grant water rights, certify water quality, approve engineering designs or authorise infrastructure operation.

## 1. Purpose

Define how Symthaea can help qualified people compare water-resilience options under incomplete evidence without turning predictions into authority.

The target is not an AI that decides where Africa's water goes. The target is an assistant that:
- makes assumptions and uncertainties explicit;
- identifies which decisions are currently supportable;
- proposes measurements that can resolve material uncertainty;
- compares intervention portfolios under matched constraints and scenarios;
- reports distributional consequences and environmental trade-offs;
- abstains when evidence, authority or safety conditions are insufficient;
- preserves the distinction between recommendation, approval and execution.

Symthaea consumes qualified physical, spatial, metrology, rights and service evidence. It must not become a second GIS, hydraulic solver, water-quality authority, legal registry or public-asset control plane.

## 2. Paradigm shifts

1. **From best project to decision boundary.** First identify what decision is being made, by whom, under which statutory powers, and what constraints are non-negotiable.
2. **From sensor count to value of information.** Select the next observation, sample, survey or inspection by expected reduction in decision loss under an explicit budget. A cheap observation that cannot change a decision may have little value.
3. **From single forecast to robust portfolio.** Compare interventions across drought, flood, source-quality, power, operator, demand, cost and supply-chain scenarios.
4. **From one weighted score to constrained Pareto alternatives.** Rights, water quality, environmental flows, minimum service and affordability floors are hard gates; only feasible options enter the trade-off set.
5. **From confidence theatre to epistemic state.** Distinguish observed, derived, modelled, synthetic, stale, disputed, conflicted, withheld and unknown evidence. A model confidence score cannot upgrade the evidence class.
6. **From central plan to polycentric cooperation.** Present options to the competent municipality, utility, community and basin institution; preserve separate powers and local knowledge.
7. **From action recommendation to proof-carrying proposal.** Every proposed survey or simulation is bound to the exact model, input digest, units, scope and sandbox; physical actuation remains separately authorised.
8. **From average welfare to distributional resilience.** Report which settlements, user groups and ecosystems gain or lose, including the worst-served cohort.

## 3. Decision record

Every decision-support run should contain:

### 3.1 Decision identity
- decision ID and revision;
- decision owner and competent authority reference;
- declared purpose and affected population/ecosystem;
- jurisdiction and applicable approval path;
- decision deadline and reversibility;
- budget, crew, instrument, compute and time limits.

### 3.2 Evidence set
- source references and digests;
- spatial and temporal support;
- measurement method, calibration and uncertainty;
- model version and validation envelope;
- evidence class and freshness;
- missing, disputed, conflicted or withheld data;
- rights, environmental-flow, quality and participation references from Mycelix.

### 3.3 Options
- do nothing / maintain existing service;
- repair and demand-management alternatives;
- wastewater recovery and fit-for-purpose reuse;
- distributed storage and recharge candidates;
- groundwater monitoring/management;
- catchment or floodplain restoration;
- desalination or new storage where screened;
- major infrastructure / transfer only as an explicit high-burden option;
- acquire further information before choosing.

Each option includes lifecycle capex/opex, embodied and operating energy, consumables, operator hours, spare-parts dependency, commissioning delay, service capacity, failure modes, residuals, ecological impacts, distributional impacts and reversibility. Unknown values remain unknown and do not default to zero.

## 4. Hard gates before ranking

The system must evaluate gates before Pareto analysis.

1. **Authority:** decision-maker, lawful competence and permissions are identified; a model cannot fill an authority gap.
2. **Human/basic service:** statutory and agreed minimum service / affordability constraints are met.
3. **Water quality:** intended-use-specific quality evidence and release come from the responsible qualified authority; Symthaea cannot issue a release.
4. **Resource availability:** physical availability is based on qualified hydrological evidence, distinct from legal entitlement and measured abstraction.
5. **Environmental flows / Reserve:** binding environmental and ecological constraints are preserved.
6. **Rights and participation:** material rights-holder, affected community and Indigenous/customary interests are surfaced; missing consultation blocks a positive recommendation where required.
7. **Safety:** engineering and public-health risks are within an independently approved envelope.
8. **Data validity:** required input, calibration, source age and model applicability are adequate.
9. **Operational viability:** competent operators, maintenance, power, spare parts, monitoring and end-of-life provision exist.

Possible dispositions:
- ELIGIBLE_FOR_COMPARISON
- INELIGIBLE_HARD_GATE
- INDETERMINATE_MISSING_EVIDENCE
- DISPUTED_REQUIRES_REVIEW
- OUT_OF_MODEL_ENVELOPE
- NOT_AUTHORISED

A failed or unknown critical gate must never be compensated by lower cost, higher output or a larger weighted benefit.

## 5. Value-of-information and investigation planning

Use Sol-Atlas's existing discrete EVSI kernel and spatial sampling work. Do not implement a duplicate EVSI engine in Symthaea.

A proposed workflow:
1. state the decision and loss of each adverse outcome;
2. record the current feasible option set;
3. identify the uncertain variable that could change the decision;
4. list candidate observations (meter check, pressure logger, water sample, borehole log, pumping test, topographic survey, satellite scene, operator interview);
5. estimate target-conditional detection/measurement likelihood and false-positive likelihood separately;
6. estimate cost, crew hours, safety constraints and time-to-result;
7. calculate information value using qualified likelihoods;
8. rank investigations under a fixed budget and show when all choices remain indeterminate.

Do not treat no detection as proof of absence. Do not use unqualified priors or likelihoods as if measured. If probabilities are not defensible, present interval or scenario bounds and abstain from a numerical EVSI claim.

## 6. Robust portfolio selection

Use scenario sets with source digests and explicit applicability:
- multi-year drought and changed rainfall seasonality;
- flood and extreme-rainfall events;
- high temperature and evaporation;
- raw-water turbidity / salinity / contaminant shock;
- grid interruption and voltage/power-quality disturbance;
- pump/treatment failure and spare-parts delays;
- operator scarcity and laboratory turnaround;
- demand growth and population change;
- tariff, financing and construction-cost shocks;
- upstream abstraction and downstream flow changes;
- ecological-flow requirements and cumulative basin development.

For each candidate option, report:
- worst-case service lower bound;
- worst-case lifecycle cost and energy upper bound;
- reliability/availability and recovery;
- water-quality/rights/Reserve gate state;
- residuals and waste burden;
- affordability and distributional impact;
- local employment and skills requirements;
- sensitivity, regret and trade-off explanation.

Keep a Pareto set rather than a single ranked winner. Where useful, include minimax regret and robust satisficing, but name the scenario set and uncertainty assumptions. Do not use optimised unless the search space, constraints, objective, solver and stopping criteria are stated.

## 7. Safe operating and proposal semantics

Compose with the proof-carrying EPANET proposal preflight:
- Symthaea PR #14601 — sandbox-only EPANET simulation proposal contract.
- Sol-Atlas PR #1049 — AquaFabric programme and source registry.
- Sol-Atlas PR #1048 — cross-scale water conservation.
- Symtropy PR #8260 — physical water ledger.
- Mycelix PR #7084 — water rights and environmental-flow evidence.
- Sol-Atlas PR #133/#134 — EVSI and spatial investigation owners, referenced in the Earth Observability integration protocol.

The proposal path must:
- bind exact model/INP bytes, solver version and unit system;
- validate an allowlisted operation schema;
- state execution_status=NOT_EXECUTED until a separately authorised sandbox run occurs;
- state physical_actuation_authorized=false;
- state legal_authority_decided=false;
- preserve human review and independent evidence receipts.

No direct pump, valve, abstraction, treatment-release or dam-control interface is added here.

## 8. Benchmark programme

Compare decision support against:
1. incumbent utility / basin planning workflow;
2. qualified human expert panel with the same evidence;
3. transparent rules-based screening;
4. single-scenario cost-benefit ranking;
5. static multi-criteria weighted score;
6. standard scenario planning;
7. conventional optimisation with the same models/constraints;
8. Symthaea-assisted evidence-constrained workflow.

Freeze information set, human hours, compute, investigation budget, decision time, model set and option universe. Use blind holdouts and paired cases.

### Metrics

| Dimension | Metric |
|---|---|
| Decision quality | Regret against independently evaluated feasible alternative set |
| Constraint integrity | Hard-gate false-pass rate; any critical false pass is a blocking defect |
| Epistemic integrity | Correct handling of stale, missing, disputed, conflicted and out-of-envelope evidence |
| Abstention | Coverage vs conditional error/risk; reasons for abstention |
| Information value | Decision improvement per investigation cost, using independently qualified likelihoods |
| Robustness | Worst-case and tail service under declared scenarios |
| Distribution | Worst-served cohort and ecosystem impact; disaggregated outcomes |
| Operations | Operator hours, maintenance complexity, downtime and recovery |
| Efficiency | Human/compute time per defensible decision |
| Reproducibility | Same inputs/model/policy produce same option set and auditable explanation |

### Proposed gates

- Zero critical hard-gate false passes in the frozen qualification panel.
- 100% of option claims trace to exact evidence/model references or are explicitly marked unknown.
- 100% of missing/stale/conflicted critical evidence leads to a blocked or indeterminate state, never a silent default.
- No decision run mixes different scenario-set or policy digests.
- Compare with equal-budget expert and incumbent baselines.
- Any probability used in EVSI must have a qualified likelihood model; otherwise use ranges and do not report precise expected value.
- Decision superiority requires independent held-out evaluation and observed decision outcomes, not synthetic scores alone.

These are proposed qualification gates, not present performance claims.

## 9. Failure and adversarial tests

Include at least:
- a cheap option violates environmental flow;
- legal entitlement exists but physical water is unavailable;
- water is physically present but legal authority is absent;
- good mean service hides a settlement receiving unsafe/intermittent supply;
- false sensor reading makes a dry borehole appear productive;
- old catchment data are silently joined to a new basin boundary;
- a forecast uses information published after the decision time;
- drought scenario omitted because it worsens the preferred project;
- a missing laboratory result is treated as compliant;
- an intervention shifts flood risk downstream;
- a pipeline transfer improves one district but worsens a neighbour's service;
- a high-confidence model predicts pipe-level location beyond the physical observability ceiling;
- a simulation proposal contains a model digest/version mismatch;
- an attractive Pareto point has no operator, spare-parts or maintenance plan.

## 10. Non-goals and authority boundary

Symthaea does not:
- decide national/basin water allocations;
- interpret law as a binding authority;
- create or validate a statutory water licence;
- establish potability or release water for use;
- sign an engineering design or safety case;
- operate a pump, valve, dam, borehole or treatment plant;
- replace utility, community, basin or regulator decisions.

The role is to improve the quality, traceability and efficiency of human reasoning while making uncertainty and disagreement visible.
