#!/usr/bin/env python3
"""Conservative evidence-independence probe for SCOM.

This module deliberately does NOT estimate a probability of truth. It groups
observations by declared provenance root, reports support/refutation/conflict,
and refuses a confidence value until a separately fitted calibrator is supplied.
It is a benchmark sidecar, not a replacement for Symthaea SocialCoherence.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping

VALID_STANCES = {"SUPPORT", "REFUTE"}

@dataclass(frozen=True)
class Observation:
    observation_id: str
    proposition_id: str
    subject_id: str
    source_id: str
    lineage_root: str | None
    stance: str
    sequence: int
    valid_until_sequence: int | None = None

@dataclass(frozen=True)
class IndependenceReport:
    proposition_id: str
    subject_id: str
    as_of_sequence: int
    status: str
    complete: bool
    observations_seen: int
    observations_active: int
    observations_stale_or_future: int
    unique_source_ids: int
    independent_lineage_roots: int
    unresolved_lineage_observations: int
    within_root_conflict_roots: tuple[str, ...]
    support_roots: tuple[str, ...]
    refute_roots: tuple[str, ...]
    calibrated_probability: float | None
    calibration_status: str
    def to_dict(self) -> dict:
        return asdict(self)

def _required(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value

def parse_observation(raw: Observation | Mapping) -> Observation:
    if isinstance(raw, Observation):
        obs = raw
    else:
        allowed = {"observation_id", "proposition_id", "subject_id", "source_id",
                   "lineage_root", "stance", "sequence", "valid_until_sequence"}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unknown observation fields: {sorted(unknown)}")
        try:
            stance = raw["stance"]
            if not isinstance(stance, str):
                raise ValueError("stance must be a string")
            obs = Observation(
                observation_id=raw["observation_id"], proposition_id=raw["proposition_id"],
                subject_id=raw["subject_id"], source_id=raw["source_id"],
                lineage_root=raw.get("lineage_root"), stance=stance.upper(),
                sequence=raw["sequence"], valid_until_sequence=raw.get("valid_until_sequence"),
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"malformed observation: {exc}") from exc
    for name in ("observation_id", "proposition_id", "subject_id", "source_id"):
        _required(getattr(obs, name), name)
    if obs.lineage_root is not None:
        _required(obs.lineage_root, "lineage_root")
    if obs.stance not in VALID_STANCES:
        raise ValueError(f"{obs.observation_id}: stance must be SUPPORT or REFUTE")
    if not isinstance(obs.sequence, int) or isinstance(obs.sequence, bool) or obs.sequence < 0:
        raise ValueError(f"{obs.observation_id}: sequence must be a non-negative integer")
    if obs.valid_until_sequence is not None:
        if (not isinstance(obs.valid_until_sequence, int) or isinstance(obs.valid_until_sequence, bool)
                or obs.valid_until_sequence < obs.sequence):
            raise ValueError(f"{obs.observation_id}: valid_until_sequence must be >= sequence")
    return obs

def aggregate_independent_evidence(
    observations: Iterable[Observation | Mapping], *, proposition_id: str,
    subject_id: str, as_of_sequence: int,
) -> IndependenceReport:
    """Collapse copied/derived reports by declared lineage root.

    Missing lineage is not silently treated as independent. It makes the
    overall status INDETERMINATE and keeps calibrated_probability unset.
    A single lineage root containing both stances is a source inconsistency.
    """
    _required(proposition_id, "proposition_id")
    _required(subject_id, "subject_id")
    if not isinstance(as_of_sequence, int) or isinstance(as_of_sequence, bool) or as_of_sequence < 0:
        raise ValueError("as_of_sequence must be a non-negative integer")
    parsed = [parse_observation(item) for item in observations]
    ids = [item.observation_id for item in parsed]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate observation_id")
    relevant = [x for x in parsed if x.proposition_id == proposition_id and x.subject_id == subject_id]
    active: list[Observation] = []
    stale_or_future = 0
    for item in relevant:
        if item.sequence > as_of_sequence or (
            item.valid_until_sequence is not None and as_of_sequence > item.valid_until_sequence
        ):
            stale_or_future += 1
        else:
            active.append(item)
    unresolved = [x for x in active if x.lineage_root is None]
    by_root: dict[str, set[str]] = {}
    for item in active:
        if item.lineage_root is not None:
            by_root.setdefault(item.lineage_root, set()).add(item.stance)
    within_conflicts = sorted(root for root, stances in by_root.items() if len(stances) > 1)
    support_roots = sorted(root for root, stances in by_root.items() if stances == {"SUPPORT"})
    refute_roots = sorted(root for root, stances in by_root.items() if stances == {"REFUTE"})
    if unresolved:
        status = "INDETERMINATE"
    elif support_roots and refute_roots or within_conflicts:
        status = "CONFLICT"
    elif support_roots:
        status = "SUPPORTS"
    elif refute_roots:
        status = "REFUTES"
    else:
        status = "UNKNOWN"
    return IndependenceReport(
        proposition_id=proposition_id, subject_id=subject_id, as_of_sequence=as_of_sequence,
        status=status, complete=not unresolved, observations_seen=len(relevant),
        observations_active=len(active), observations_stale_or_future=stale_or_future,
        unique_source_ids=len({x.source_id for x in active}),
        independent_lineage_roots=len(by_root), unresolved_lineage_observations=len(unresolved),
        within_root_conflict_roots=tuple(within_conflicts), support_roots=tuple(support_roots),
        refute_roots=tuple(refute_roots), calibrated_probability=None, calibration_status="NOT_FITTED",
    )

def legacy_observation_confidence(observation_count: int, *, initial: float = 0.1, increment: float = 0.05) -> float:
    """Reproduce SocialCoherence's current count-based confidence heuristic."""
    if not isinstance(observation_count, int) or isinstance(observation_count, bool) or observation_count < 0:
        raise ValueError("observation_count must be a non-negative integer")
    if not 0.0 <= initial <= 1.0 or not 0.0 <= increment <= 1.0:
        raise ValueError("initial and increment must be in [0, 1]")
    return min(0.95, initial + increment * observation_count)

def compare_copy_inflation(*, original_sources: int, copies_per_source: int) -> dict:
    """Counterfactual: duplicate each root without adding independent evidence."""
    if original_sources < 0 or copies_per_source < 1:
        raise ValueError("original_sources must be >= 0 and copies_per_source >= 1")
    observations = original_sources * copies_per_source
    roots = original_sources
    return {
        "independent_roots": roots,
        "observations_after_copying": observations,
        "legacy_count_based_confidence": legacy_observation_confidence(observations),
        "independence_aware_status": "UNKNOWN" if roots == 0 else "SUPPORTS",
        "independence_aware_evidence_roots": roots,
        "independence_aware_probability": None,
        "probability_note": "No probability is emitted without a fitted, held-out calibrator.",
    }
