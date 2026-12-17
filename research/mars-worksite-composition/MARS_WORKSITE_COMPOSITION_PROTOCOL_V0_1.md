# MARS-WORKSITE-COMPOSITION-001 — mission manifest and trace contract v0.1

## Objective

Test one end-to-end synthetic worksite mission without creating a second fleet scheduler or robot runtime. The first slice is a manifest/trace contract, not planning or control.

## Ownership composition

- Symthaea ROB-SPEC #6033: platform, role and capability matching.
- Symthaea ROB-TOOL #6038: exact tool, host, exchange and calibration state.
- Symthaea ROB-CELL #6039: application/workcell/infrastructure/fleet composition.
- Symtropy #1595: shared scenario identity, initial world, fault schedule, observables and assertions.
- Symtropy #3605: accepted construction functional units and independent output acceptance.
- Symtropy #3628: endurance, wear, maintenance and total-workflow productivity.
- Symtropy #5657: evidence-carrying stage transitions and recovery.
- Symtropy #8164: mission-level commissioning and human-arrival gate.
- Symtropy #8172: repair and requalification route evidence.

## Core distinctions

```
task assigned != task authorized
command acknowledged != task executed
robot_claim_complete != independently accepted output
path planned != path physically available now
robot qualified != robot + tool + workcell task qualified
```

The manifest is synthetic-only. Physical actuation is forbidden by this schema. A future physical profile requires its own authority, safety, commissioning and ODD evidence, not an enum switch in this contract.

## Trace semantics

A task is represented by:
- exact platform and tool configuration;
- capability profile reference;
- all-of dependencies and explicit any-of dependency groups;
- infrastructure and resource claims;
- preconditions and postconditions;
- execution status;
- event trace with distinct request, acknowledgement, robot claim, controller observation, independent observation, inspection, acceptance, rejection, hold, fault and recovery events.

An independently accepted task requires:
1. current qualified platform capability;
2. current qualified tool/configuration and calibration;
3. an independent observation;
4. an inspection result;
5. an independent acceptance event;
6. acceptance receipt identity that matches the task's accepted evidence reference;
7. all mandatory predecessor tasks independently accepted.

A controller completion claim cannot promote itself to an accepted output.

## Unknowns and ground truth

Controller-visible observations and evaluator-only truth are separate manifest fields. The controller view may retain partial coverage, unquantified uncertainty, stale observations and unknown regions. The evaluator oracle can test these without exposing the hidden truth to the planner.

## Initial scenario

The checked-in fixture describes only an abstract synthetic worksite:
- survey rover;
- cargo carrier;
- mobile manipulator with metrology tool;
- relay, charging bus, inspection bay and staging area;
- one survey → cargo transfer → inspection task dependency chain;
- hidden evaluator truth for an unobserved sector;
- localization, preserve-boundary and shared-power faults.

No coordinates, actual site geometry, robot hardware or physical performance values are claimed.

## Benchmarks

Freeze at least 30 adversarial cases before any planner comparison. Compare sequential single-robot, nearest-capable/earliest-available, centralized provider, decentralized allocation and uncertainty-aware bounded allocation under identical capability sets, observations, resource budgets, fault schedules and compute. Report accepted functional units, decision regret, resource use, travel/idle time, handoff correctness, false acceptance, safe holds, rework, recovery and common-cause exposure separately.

No composite success score. Never count a faster unsafe or unaccepted plan as an improvement.

## Claim ceiling

Passing this contract validates only structure and evidence-stage semantics for synthetic worksite traces. It proves no Mars mobility, excavation, construction quality, mission throughput, safety, planetary protection or flight readiness.


## Benchmark-validity requirements

Compose Symthaea #11775. Freeze development, validation and held-out test splits by independent worksite/mission seed and source lineage, not by frames or repeated events. Record repeated-selection/tuning exposure. Include a low-capacity probe baseline, privileged-input ablations, paired seeds/initial states and all failed/unknown/censored runs. Use mission/episode/worksite as the independent unit and a predeclared cluster-aware uncertainty method. A raw success score from a shortcut-solvable or contaminated benchmark is not eligible for a transfer/SOTA claim.


External benchmark-validity anchor: the June 2026 CoRL audit "What Are We Actually Benchmarking in Robot Manipulation?" (arXiv:2606.04233) identifies shortcut solvability, statistical significance, creeping overfitting and data-source dependence as distinct failure modes: https://arxiv.org/abs/2606.04233.
