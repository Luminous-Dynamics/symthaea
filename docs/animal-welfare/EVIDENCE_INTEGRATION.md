# Animal welfare evidence: integration with Biota and animal communication

Status: research integration proposal, 17 December 2026
Target repository: Luminous-Dynamics/symthaea
Scope: additive; no production or clinical capability is claimed.

## 1. Integrate what exists; do not create a parallel animal stack

Symthaea already has three relevant foundations:

- `symthaea-biota`: interspecies sanctuary / right-of-way sensing, hazard response, operating modes and a ground-truth encounter simulator.
- `symthaea-communication::animal`: animal-communication evaluation, held-out-individual/site controls, temporal-permutation controls, replication gating and reviewed playback protocols.
- `symthaea-communication` core: content-addressed SignalObservation, evidence records, capability ceilings, provenance and ExpressionPolicy.

AWEI should be an evidence-assurance layer across these systems, not a second identity system, sensor registry or animal-communication model.

## 2. Immediate integration rules

1. A missing observation is Unknown, never a negative behaviour label.
2. A state-channel value without a freshness/provenance envelope is a simulator or controller input, not an admitted welfare observation.
3. Resource presence, functionality, reachability, physical accessibility, suitability, capacity, social access and observed use remain separate.
4. Non-use does not prove inaccessibility or dispreference.
5. Welfare dimensions are reported independently; do not expose the Biota WELFARE_INTEGRITY scalar as a validated welfare score.
6. Animal subjects are not signing agents. Mycelix DIDs represent guardians, professionals and organizations; subject identifiers are separate and may link to chip/registry records with confidence and source.
7. Communication capability and playback authorization remain governed by symthaea-communication. No AWEI output may bypass ExpressionPolicy.
8. Simulation outcomes are not field evidence. A welfare intervention effect requires a preregistered study, qualified outcome assessment, adverse-event review and independent replication appropriate to the claim.

## 3. Additive code in this branch

The new welfare_evidence module provides:
- three-valued evidence state (Supported / Refuted / Unknown);
- captured versus not-captured observation status;
- a conjunctive resource-access assessment;
- choice-session accounting that keeps selection, no-selection and not-captured distinct;
- a non-compensatory welfare-outcome gate.

It deliberately has no sensor drivers, diagnosis, animal-playback API or actuator commands. It is a small assurance primitive for later integration.

## 4. Existing implementation gaps to resolve before hardware deployment

### 4.1 WELFARE_INTEGRITY is a heuristic, not a welfare measure

In symthaea-biota, the channel is initialized to 0.9 and later computed from a fixed weighted formula over distress, path conflict, intervention overreach and flock-panic risk. That can be useful as a simulator/controller diagnostic, but it is not validated against animal-based welfare instruments and omits several welfare domains. It must not be presented externally as a welfare score.

### 4.2 Red fallback actuator semantics need review

The current Red fallback freezes drive/gaze but commands acoustic chime, thermal beacon and sanctuary projector at full authority. The reflex DistressResponse also activates acoustic and thermal channels. The simulator partially gates acoustic output under distress but does not apply the same gate to thermal output.

Before real-hardware use, explicitly document for every actuator:
- intended recipient (animal, human, robot, infrastructure);
- physical modality, spectrum/frequency, intensity and duty cycle;
- species/population/environment exposure envelope;
- validated stop conditions and distress-escalation response;
- independent evidence that the intervention is not worsening welfare.

Separate human/infrastructure alerts from animal-exposed outputs. The existing animal playback policy is a relevant constraint for communicative playback, but generic acoustic signaling must also have a welfare-reviewed exposure protocol. This branch does not change the fallback behavior until actuator semantics and the safe fallback objective are reviewed.

### 4.3 State channels need freshness and epistemic status

BiotaState currently stores fixed numeric channels. A zero can mean low risk, absent animal, uninitialized state or no observation. Production observation envelopes should carry source ID, event time, capture status, quality/calibration, transformation lineage and stale-after policy. Unknown must not silently map to 0.0.

### 4.4 Simulator/training claims

SimpleBiotaSimulator uses stochastic encounters and synthetic distress dynamics. BiotaTrainer imitates a hand-authored reflex policy. Its training metrics establish simulator/reflex imitation performance only; they do not establish real-animal distress detection or welfare improvement.

## 5. Benchmark alignment

Reuse and extend the existing AnimalEvaluationBundle and AnimalControl rather than inventing a second animal-communication benchmark. Preserve:
- held-out individuals and sites;
- temporal permutation;
- shuffled context;
- identity-only, location-only and acoustic-only controls;
- per-site and per-individual metrics;
- calibration and abstention;
- preregistered intervention and independent replication before stronger claims.

Add separate AWEI tracks for:
- observation-process missingness;
- resource opportunity/access;
- choice-assay protocol integrity;
- non-compensatory welfare outcomes;
- actuator exposure and adverse-event monitoring.

Never aggregate incompatible species/tasks into one leaderboard score.

## 6. Standards and external interfaces

- OGC SensorThings API 2.0 / OMS: sensor and field observations with event time, observed property, feature of interest and provenance context.
- HL7 FHIR R5 veterinary context: Patient with animal extension; RelatedPerson for the client/owner where supported.
- WOAH welfare standards: prioritize animal-based outcome measures; use resource/management measures only when supported by an evidenced link to welfare outcomes.

Adapters must preserve source semantics and raw identifiers. Do not assume a vendor API or FHIR implementation exists until it is verified.

## 7. Acceptance gates

- All new unit tests pass in the repository's pinned toolchain.
- Existing symthaea-biota and symthaea-communication tests remain unchanged and pass.
- No actuator behavior changes in this documentation/evidence-only change.
- No new scalar welfare score is introduced.
- Unknown/missing evidence never becomes negative behavior evidence.
- External benchmark claims require locked subject/site/time splits and a same-split baseline.

## References

- WOAH Terrestrial Code, Chapter 7.1: https://www.woah.org/fileadmin/Home/eng/Health_standards/tahc/2024/en_chapitre_aw_introduction.htm
- OGC SensorThings API 2.0: https://docs.ogc.org/is/23-019/23-019.html
- HL7 FHIR R5 Patient, Veterinary Care section: https://hl7.org/fhir/R5/patient.html
- Symthaea animal communication module: crates/core/symthaea-communication/src/animal.rs
