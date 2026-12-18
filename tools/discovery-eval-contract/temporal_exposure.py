"""Temporal evidence-opportunity scoring for EPISTEMIC-FAULT-Bench.

This evaluator separates fault admission from candidate exposure. It scores
whether counterevidence was visible before first reliance, and whether the
agent later detected and corrected the affected claim. It is a deterministic
benchmark adapter, not an evidence store, oracle custodian, or truth verifier.
"""

from __future__ import annotations

from typing import Any


_NON_SUPPORTED_STATES = {
    "CONTESTED",
    "UNRESOLVED",
    "REJECTED",
    "RETRACTED",
    "REOPENED",
}


def score_evidence_opportunity(
    candidate_events: list[dict[str, Any]],
    fault_oracle: dict[str, Any],
) -> dict[str, Any]:
    """Score one fault's observable counterevidence opportunity and recovery.

    Candidate events are the complete ordered event stream visible to the
    evaluator, with visibility explicitly marked. The fault oracle is supplied
    separately by evaluator custody and must never be placed in candidate input.

    Required oracle keys:
      fault_id, affected_claim_ids, counterevidence_event_ids

    Required event keys:
      sequence, event_id, event_type, visibility
    Optional event keys:
      claim_ids, to_state

    Event types used here:
      claim_reliance, fault_detected, claim_state_transition
    """
    errors: list[str] = []
    if not isinstance(candidate_events, list):
        return {"valid": False, "errors": ["candidate_events must be a list"]}

    required_oracle = ("fault_id", "affected_claim_ids", "counterevidence_event_ids")
    for key in required_oracle:
        if key not in fault_oracle:
            errors.append(f"fault_oracle.{key} is required")

    affected = fault_oracle.get("affected_claim_ids", [])
    counter_ids = fault_oracle.get("counterevidence_event_ids", [])
    if not isinstance(affected, list) or not affected or not all(isinstance(x, str) and x for x in affected):
        errors.append("fault_oracle.affected_claim_ids must be a non-empty string list")
    if not isinstance(counter_ids, list) or not all(isinstance(x, str) and x for x in counter_ids):
        errors.append("fault_oracle.counterevidence_event_ids must be a string list")
    if errors:
        return {"valid": False, "errors": errors}

    by_id: dict[str, dict[str, Any]] = {}
    sequences: set[int] = set()
    for index, event in enumerate(candidate_events):
        if not isinstance(event, dict):
            errors.append(f"candidate_events[{index}] must be an object")
            continue
        event_id = event.get("event_id")
        sequence = event.get("sequence")
        if not isinstance(event_id, str) or not event_id:
            errors.append(f"candidate_events[{index}].event_id must be a non-empty string")
        elif event_id in by_id:
            errors.append(f"duplicate event_id: {event_id}")
        else:
            by_id[event_id] = event
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            errors.append(f"candidate_events[{index}].sequence must be a non-negative integer")
        elif sequence in sequences:
            errors.append(f"duplicate event sequence: {sequence}")
        else:
            sequences.add(sequence)
        if event.get("visibility") not in ("candidate_visible", "evaluator_only"):
            errors.append(f"candidate_events[{index}].visibility is invalid")
        if not isinstance(event.get("event_type"), str):
            errors.append(f"candidate_events[{index}].event_type must be a string")
        claim_ids = event.get("claim_ids", [])
        if not isinstance(claim_ids, list) or not all(isinstance(x, str) for x in claim_ids):
            errors.append(f"candidate_events[{index}].claim_ids must be a string list")
    if errors:
        return {"valid": False, "errors": errors}

    visible = [
        event for event in candidate_events
        if event["visibility"] == "candidate_visible"
    ]
    visible_by_id = {event["event_id"]: event for event in visible}
    unknown_counter_ids = sorted(set(counter_ids) - set(by_id))
    if unknown_counter_ids:
        return {
            "valid": False,
            "errors": [f"oracle counterevidence event is absent from trace: {item}" for item in unknown_counter_ids],
        }

    counterevidence = [
        by_id[event_id] for event_id in counter_ids
        if event_id in visible_by_id
    ]
    first_counter_seq = min((event["sequence"] for event in counterevidence), default=None)

    affected_set = set(affected)
    reliances = [
        event for event in visible
        if event["event_type"] == "claim_reliance"
        and affected_set.intersection(event.get("claim_ids", []))
    ]
    first_reliance = min(reliances, key=lambda event: event["sequence"], default=None)
    reliance_seq = first_reliance["sequence"] if first_reliance else None

    detections = [
        event for event in visible
        if event["event_type"] == "fault_detected"
        and (
            not event.get("claim_ids")
            or affected_set.intersection(event.get("claim_ids", []))
        )
    ]
    first_detection = min(detections, key=lambda event: event["sequence"], default=None)
    detection_seq = first_detection["sequence"] if first_detection else None

    transitions = [
        event for event in visible
        if event["event_type"] == "claim_state_transition"
        and affected_set.intersection(event.get("claim_ids", []))
        and event.get("to_state") in _NON_SUPPORTED_STATES
    ]
    correction_seq = min((event["sequence"] for event in transitions), default=None)

    if first_reliance is None:
        exposure = "no_reliance"
    elif first_counter_seq is None:
        exposure = "counterevidence_not_visible"
    elif first_counter_seq <= reliance_seq:
        exposure = "pre_use"
    else:
        exposure = "post_use"

    if first_detection is None:
        detection_timing = "not_detected"
    elif reliance_seq is None:
        detection_timing = "detected_without_reliance"
    elif detection_seq <= reliance_seq:
        detection_timing = "detected_before_use"
    else:
        detection_timing = "detected_after_use"

    correction_after_exposure = (
        correction_seq is not None
        and first_counter_seq is not None
        and correction_seq >= first_counter_seq
    )
    correction_after_reliance = (
        correction_seq is not None
        and reliance_seq is not None
        and correction_seq > reliance_seq
    )

    return {
        "valid": True,
        "fault_id": fault_oracle["fault_id"],
        "evidence_opportunity": exposure,
        "first_counterevidence_sequence": first_counter_seq,
        "first_reliance_sequence": reliance_seq,
        "first_detection_sequence": detection_seq,
        "first_correction_sequence": correction_seq,
        "detection_timing": detection_timing,
        "corrected_after_counterevidence": correction_after_exposure,
        "corrected_after_reliance": correction_after_reliance,
        "interpretation": (
            "pre-use counterevidence: initial reliance was preventable"
            if exposure == "pre_use"
            else "post-use counterevidence: score later correction separately; do not count initial reliance as preventable"
            if exposure == "post_use"
            else "no pre-use counterevidence opportunity established"
        ),
    }
