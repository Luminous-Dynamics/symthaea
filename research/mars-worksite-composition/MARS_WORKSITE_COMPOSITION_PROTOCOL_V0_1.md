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


## External baseline families and fair comparison

The industry already has mature task-specific construction automation. The Mars benchmark should compare to those systems on the tasks they actually perform, then test the integration gap; it must not imply a generic Mars robot is already superior.

### Terrestrial construction automation

- **Dusty Robotics FieldPrinter 2:** the vendor specifies ±1/16 in (about 1.6 mm) print accuracy and reports more than 300 million square feet across 1,000+ buildings. Its workflow depends on surveyed control points, a coordinated BIM/CAD model, a prepared slab and a human operator. Treat performance/coverage as vendor-reported. It is a strong comparator for coordinate-frame integrity, design-to-field fidelity, accepted layout units and total workflow productivity—not excavation, canyon traversal or planetary construction.
  Sources: https://support.dustyrobotics.com/hc/en-us/articles/52682349645851-FieldPrinter-Specs and https://www.dustyrobotics.com/discover/layout-robot

- **Built Robotics Gen 1 piling:** ARENA records 1,723 piles installed in a 5 MW Australian solar pilot during 2025. The report also calls out hardware wear/fatigue, downtime, sensing/QA improvement, sequencing, logistics and pile handling. This is a useful construction-cycle and endurance reference, but it is one task and one pilot, not evidence of general construction autonomy or long-term fleet reliability.
  Source: https://arena.gov.au/knowledge-bank/built-robotics-australian-robotic-piling-deployment-for-large-scale-solar-lesson-learnt-report-1/

### Lunar surface construction / ISAM adjacent baselines

NASA's 2026 ISAM State of Play groups surface infrastructure under excavation, construction, outfitting and operations; it separates deployable/assembled methods from ISRU-based construction. It describes:
- TLT: development/demonstration of the technologies required for autonomous robotic assembly and joining of a 50 m truss-based tower concept.
- ARMADAS: autonomous assembly of a small voxel-based shelter, including wire routing and functional module outfitting.
- GITAI: an R1 rover and IN1 arm-based demonstration assembling a 5 m modular communications tower.
- GaLORE and molten-regolith electrolysis development for extracting oxygen/metals from lunar regolith; MMPACT and Redwire Mason for horizontal surface infrastructure; REACT for regolith-polymer composite construction in thermal-vacuum testing.

These are lunar-focused technology demonstrations/development, with differing test and evidence classes. Do not describe them as Mars field deployment, a proven industrial supply chain or settlement-scale self-replication.
Source: NASA 2026 ISAM State of Play, Surface Infrastructure section: https://assets.science.nasa.gov/content/dam/science/missions/isam/ISAM_State_of_Play_2026.pdf

### Extreme-environment autonomy

JPL NeBula / Team CoSTAR remains the principal demonstrated reference for heterogeneous robots, belief-aware autonomy, GPS-denied mapping, mesh communications and Martian-analogue cave exploration. It is an upstream perception/navigation/team-autonomy comparator. Our benchmark consumes matched mapping and pose products; it does not claim a better SLAM system by using an unrelated synthetic worksite.

Sources: https://robotics.jpl.nasa.gov/what-we-do/research-tasks/nebula-autonomy/ and https://www.jpl.nasa.gov/capabilities/robotics/nebula/

### Benchmark validity and comparison rules

The June 2026 CoRL audit identifies shortcut solvability, weak statistical significance, creeping overfit and data-source dependence as independent benchmark failure modes. Apply Symthaea #11775's diagnostics before any SOTA or transfer claim:
- low-capacity probe and privileged-input ablations;
- held-out site/source/robot/tool lineage, not random frames;
- mission/episode/worksite seed as the statistical unit, with clustering where robots, crews or infrastructure are shared;
- paired seeds and predeclared primary metrics/stopping rules;
- full denominators for failures, unknowns, timeouts, safe holds and censored episodes;
- exact artifact/configuration digests and repeated-selection history.

Source: https://arxiv.org/abs/2606.04233

The comparison should be a multidimensional Pareto frontier across accepted output, stage completion, resource use, time-to-recovery, rework, false acceptance, intervention, availability and common-cause exposure. A faster unaccepted output or an unsafe task completion is not an improvement.
