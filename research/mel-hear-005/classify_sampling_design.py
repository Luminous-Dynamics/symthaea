#!/usr/bin/env python3
"""Fail-closed structural classifier for MEL-HEAR-005 sampling panels.

This classifies declared IDs/incidence only. It does not authenticate people,
consent, lineage, independence, representativeness, or eligibility for a
population confidence interval.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

PANEL_SCHEMA = "mel-hear-005-sampling-design-panel-v1"
DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
RECORD_KEYS = {
    "record_id",
    "source_work_id",
    "performer_ids",
    "session_id",
    "ensemble_id",
}


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _canonical_panel(panel):
    records = []
    for record in panel["records"]:
        records.append({
            "record_id": record["record_id"],
            "source_work_id": record["source_work_id"],
            "performer_ids": sorted(record["performer_ids"]),
            "session_id": record["session_id"],
            "ensemble_id": record["ensemble_id"],
        })
    records.sort(key=lambda record: record["record_id"])
    return {
        "schema": panel["schema"],
        "study_id": panel["study_id"],
        "sampling_frame_sha256": panel["sampling_frame_sha256"],
        "records": records,
    }


def classify_panel(panel):
    """Return a deterministic design label and conservative inference ceiling."""
    problems = []

    if not isinstance(panel, dict):
        return _insufficient(["panel must be a JSON object"])

    expected_panel_keys = {
        "schema", "study_id", "sampling_frame_sha256", "records"
    }
    if set(panel) != expected_panel_keys:
        problems.append("panel keys must be exactly schema, study_id, sampling_frame_sha256, records")
    if panel.get("schema") != PANEL_SCHEMA:
        problems.append("unsupported or missing panel schema")
    if not _nonempty(panel.get("study_id")):
        problems.append("study_id is missing or empty")
    if not isinstance(panel.get("sampling_frame_sha256"), str) or not DIGEST_RE.fullmatch(
        panel["sampling_frame_sha256"]
    ):
        problems.append("sampling_frame_sha256 must be 64 lowercase hexadecimal characters")
    if not isinstance(panel.get("records"), list) or not panel["records"]:
        problems.append("records must be a non-empty array")

    if problems:
        return _insufficient(problems)

    seen_record_ids = set()
    work_performers = {}
    performer_works = {}
    session_works = {}
    session_cells = {}
    ensemble_members = {}
    ensemble_works = {}
    work_ids = set()
    performer_ids = set()
    session_ids = set()

    for index, record in enumerate(panel["records"]):
        prefix = f"record[{index}]"
        if not isinstance(record, dict) or set(record) != RECORD_KEYS:
            problems.append(f"{prefix} keys must be exactly {sorted(RECORD_KEYS)}")
            continue

        record_id = record["record_id"]
        work_id = record["source_work_id"]
        session_id = record["session_id"]
        performers = record["performer_ids"]
        ensemble_id = record["ensemble_id"]

        if not _nonempty(record_id):
            problems.append(f"{prefix} has missing record_id")
        elif record_id in seen_record_ids:
            problems.append(f"duplicate record_id: {record_id}")
        else:
            seen_record_ids.add(record_id)

        if not _nonempty(work_id):
            problems.append(f"{prefix} has missing source_work_id")
            continue
        if not _nonempty(session_id):
            problems.append(f"{prefix} has missing session_id")
            continue
        if not isinstance(performers, list) or not performers:
            problems.append(f"{prefix} performer_ids must be a non-empty array")
            continue
        if any(not _nonempty(value) for value in performers):
            problems.append(f"{prefix} has an empty performer identity")
            continue
        if len(set(performers)) != len(performers):
            problems.append(f"{prefix} repeats a performer identity")
            continue
        if ensemble_id is not None and not _nonempty(ensemble_id):
            problems.append(f"{prefix} has an invalid ensemble_id")
            continue

        work_ids.add(work_id)
        session_ids.add(session_id)
        cell = (work_id, tuple(sorted(performers)))
        work_performers.setdefault(work_id, set()).update(performers)
        session_works.setdefault(session_id, set()).add(work_id)
        session_cells.setdefault(session_id, set()).add(cell)

        for performer in performers:
            performer_ids.add(performer)
            performer_works.setdefault(performer, set()).add(work_id)

        if ensemble_id is not None:
            ensemble_members.setdefault((work_id, ensemble_id), set()).update(performers)
            ensemble_works.setdefault(ensemble_id, set()).add(work_id)

    if problems:
        return _insufficient(sorted(set(problems)))

    multi_member_records = [
        record for record in panel["records"] if len(record["performer_ids"]) > 1
    ]
    ensemble_has_multiple_members = any(
        len(members) > 1 for members in ensemble_members.values()
    )

    if multi_member_records or ensemble_has_multiple_members:
        design = "EnsembleOrMultiPerformerMembership"
        reasons = [
            "at least one record or declared ensemble has set-valued performer membership",
            "do not duplicate an ensemble record once per performer as independent observations",
        ]
        profile = "descriptive-only until an ensemble/set-membership estimand is preregistered and qualified"
    else:
        performer_crossed = any(
            len(works) > 1 for works in performer_works.values()
        )
        session_crossed = any(
            len(works) > 1 for works in session_works.values()
        )
        ensemble_crossed = any(
            len(works) > 1 for works in ensemble_works.values()
        )
        crossed_axes = [
            axis for axis, present in (
                ("performer", performer_crossed),
                ("session", session_crossed),
                ("ensemble", ensemble_crossed),
            ) if present
        ]
        if len(crossed_axes) > 1:
            design = "CrossedAdditionalAxes"
            reasons = [
                f"shared dependence axis detected: {axis}"
                for axis in crossed_axes
            ]
            reasons.append(
                "a two-way work-performer profile does not account for all shared axes"
            )
            profile = "descriptive-only pending an explicit multiway dependence profile"
        elif performer_crossed:
            design = "CrossedWorkPerformer"
            reasons = [
                "at least one pseudonymous performer locator appears in multiple source works",
                "source-work-only resampling does not represent both declared dependence axes",
            ]
            profile = "crossed work-performer research profile only; no confirmatory population interval from this classifier"
        elif session_crossed:
            design = "CrossedAdditionalSessionAxis"
            reasons = [
                "at least one recording session locator spans multiple source works",
                "a work-performer two-way profile does not account for the additional shared session axis",
            ]
            profile = "descriptive-only pending an explicit multiway work-performer-session design"
        elif ensemble_crossed:
            design = "CrossedEnsembleAxis"
            reasons = [
                "at least one ensemble locator appears in multiple source works",
                "a work-performer profile does not account for the shared ensemble axis",
            ]
            profile = "descriptive-only pending an explicit work-performer-ensemble estimand"
        else:
            repeated_nested_sessions = False
            for session, cells in session_cells.items():
                if len(cells) > 1:
                    # Multiple performer cells in one work-session are nested at work
                    # only if they do not span works; this is still a shared session.
                    repeated_nested_sessions = True
            repeated_cell_sessions = {}
            for record in panel["records"]:
                for performer in record["performer_ids"]:
                    repeated_cell_sessions.setdefault(
                        (record["source_work_id"], performer), set()
                    ).add(record["session_id"])
            repeated_nested_sessions = repeated_nested_sessions or any(
                len(sessions) > 1 for sessions in repeated_cell_sessions.values()
            )
    
            if repeated_nested_sessions:
                design = "NestedSessionsWithinWork"
                reasons = [
                    "performer identities are nested within one source work each",
                    "session locators are confined to their source-work cluster",
                    "source-work resampling can retain nested session dependence if works are independently sampled",
                ]
                profile = "source-work bootstrap v1 is a candidate only with independent-work sampling evidence"
            else:
                design = "WorkDisjointIndependentClusters"
                reasons = [
                    "no performer locator appears across multiple source works",
                    "no session locator appears across multiple source works",
                ]
                profile = "source-work bootstrap v1 is a candidate only with independent-work sampling evidence"

    canonical = json.dumps(
        _canonical_panel(panel), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        "schema": "mel-hear-005-sampling-design-classification-v1",
        "study_id": panel["study_id"],
        "design_class": design,
        "candidate_inference_profile": profile,
        "source_work_clusters": len(work_ids),
        "performer_locators": len(performer_ids),
        "session_locators": len(session_ids),
        "work_performer_cells": len({
            (record["source_work_id"], performer)
            for record in panel["records"]
            for performer in record["performer_ids"]
        }),
        "record_count": len(panel["records"]),
        "reasons": reasons,
        "design_identity_sha256": hashlib.sha256(canonical).hexdigest(),
        "population_interval_eligible": False,
        "claim_ceiling": (
            "structural incidence classification only; digest-shaped IDs and "
            "a sampling-frame digest do not authenticate identity, independence, "
            "consent, rights, or population representativeness"
        ),
    }


def _insufficient(problems):
    return {
        "schema": "mel-hear-005-sampling-design-classification-v1",
        "design_class": "InsufficientlyIdentified",
        "candidate_inference_profile": "descriptive-only; no population interval",
        "reasons": sorted(set(problems)),
        "population_interval_eligible": False,
        "claim_ceiling": (
            "missing or inconsistent structural metadata; no independence or "
            "population claim is available"
        ),
    }


def main():
    if len(sys.argv) > 2:
        raise SystemExit("usage: classify_sampling_design.py [panel.json|-]")
    if len(sys.argv) == 1 or sys.argv[1] == "-":
        source = sys.stdin.read()
    else:
        source = Path(sys.argv[1]).read_text(encoding="utf-8")
    try:
        panel = json.loads(source)
    except json.JSONDecodeError as error:
        raise SystemExit(f"invalid sampling panel JSON: {error}") from error
    print(json.dumps(classify_panel(panel), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
