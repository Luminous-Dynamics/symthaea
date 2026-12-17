#!/usr/bin/env python3
"""Validate the frozen Symthaea Temporal Evidence Memory fixtures.

This validates fixture structure, record references, source lineage, the
complete lifecycle log, and each query's knowledge-time view. Its lifecycle
replay is a fixture-side contract check, not the Rust implementation. It does
not run the Rust store, a retriever, or an answer model.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "manifest.json"
CASES_PATH = ROOT / "cases.jsonl"
ALLOWED_STATUSES = {"supported", "contested", "unknown"}
ALLOWED_TRANSITIONS = {
    "retain",
    "contest",
    "resolve_conflict",
    "supersede",
    "retract",
    "expire",
}


class ValidationError(Exception):
    """Raised when a benchmark fixture violates its manifest contract."""


def fail(message: str) -> None:
    raise ValidationError(message)


def parse_time(value: str, context: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError) as error:
        fail(f"{context}: invalid RFC 3339 timestamp: {value!r} ({error})")
    if parsed.tzinfo is None:
        fail(f"{context}: timestamp must include a timezone: {value!r}")
    return parsed


def require_string_list(value: Any, context: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        fail(f"{context}: expected a list of non-empty strings")
    if len(value) != len(set(value)):
        fail(f"{context}: duplicate identifiers")
    return value


def validate_record(
    record: dict[str, Any],
    known_records: dict[str, dict[str, Any]],
    context: str,
) -> None:
    record_id = record.get("record_id")
    if not isinstance(record_id, str) or not record_id.strip():
        fail(f"{context}: missing record_id")
    if record_id in known_records:
        fail(f"{context}: duplicate record_id {record_id}")

    recorded_at = parse_time(record.get("recorded_at"), f"{context}.recorded_at")
    valid_time = record.get("valid_time")
    if not isinstance(valid_time, dict):
        fail(f"{context}: valid_time must be an object")
    valid_from = valid_time.get("valid_from")
    valid_until = valid_time.get("valid_until")
    start = parse_time(valid_from, f"{context}.valid_from") if valid_from else None
    end = parse_time(valid_until, f"{context}.valid_until") if valid_until else None
    if start is not None and end is not None and start >= end:
        fail(f"{context}: valid_time must be a non-empty half-open interval")

    sources = require_string_list(
        record.get("source_record_ids"), f"{context}.source_record_ids"
    )
    evidence = require_string_list(
        record.get("evidence_ids"), f"{context}.evidence_ids"
    )
    if record_id in sources or record_id in evidence:
        fail(f"{context}: record cannot reference itself")

    for reference in sources + evidence:
        prior = known_records.get(reference)
        if prior is None:
            fail(f"{context}: reference {reference} is missing or not inserted first")
        prior_time = parse_time(prior["recorded_at"], f"{context}.{reference}")
        if prior_time > recorded_at:
            fail(f"{context}: {record_id} references future record {reference}")

    payload = record.get("payload")
    if not isinstance(payload, dict):
        fail(f"{context}: payload must be an object")
    kind = payload.get("kind")
    if kind == "observation":
        if not isinstance(payload.get("text"), str):
            fail(f"{context}: observation text is required")
        timing = payload.get("timing")
        if not isinstance(timing, dict):
            fail(f"{context}: observation timing is required")
        start_s = timing.get("start_s")
        end_s = timing.get("end_s")
        if not isinstance(start_s, (int, float)) or not isinstance(
            end_s, (int, float)
        ):
            fail(f"{context}: observation timing must use numeric Unix seconds")
        if start_s > end_s:
            fail(f"{context}: observation timing is reversed")
    elif kind == "meaning_hypothesis":
        for field in (
            "id",
            "event_frame",
            "supporting_evidence",
            "contradicting_evidence",
        ):
            if field not in payload:
                fail(f"{context}: hypothesis missing {field}")
        supports = require_string_list(
            payload["supporting_evidence"], f"{context}.supporting_evidence"
        )
        contradicts = require_string_list(
            payload["contradicting_evidence"], f"{context}.contradicting_evidence"
        )
        for evidence_id in supports + contradicts:
            if evidence_id not in evidence:
                fail(f"{context}: hypothesis evidence {evidence_id} is not indexed")
        confidence = payload.get("confidence")
        if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            fail(f"{context}: confidence must be in [0, 1]")
    else:
        fail(f"{context}: unsupported payload kind {kind!r}")

    known_records[record_id] = record


def validate_event(
    event: dict[str, Any],
    known_records: dict[str, dict[str, Any]],
    context: str,
) -> None:
    target_id = event.get("target_record_id")
    target = known_records.get(target_id)
    if target is None:
        fail(f"{context}: target record {target_id!r} does not exist")
    event_time = parse_time(event.get("recorded_at"), f"{context}.recorded_at")
    target_time = parse_time(target["recorded_at"], f"{context}.target")
    if event_time < target_time:
        fail(f"{context}: event predates its target")

    evidence_ids = require_string_list(event.get("evidence_ids"), f"{context}.evidence_ids")
    for evidence_id in evidence_ids:
        evidence = known_records.get(evidence_id)
        if evidence is None:
            fail(f"{context}: event evidence {evidence_id} does not exist")
        evidence_time = parse_time(evidence["recorded_at"], f"{context}.{evidence_id}")
        if evidence_time > event_time:
            fail(f"{context}: event cites future record {evidence_id}")

    transition = event.get("transition")
    if not isinstance(transition, dict):
        fail(f"{context}: transition must be an object")
    kind = transition.get("kind")
    if kind not in ALLOWED_TRANSITIONS:
        fail(f"{context}: unknown transition {kind!r}")
    if kind == "contest":
        conflicting_id = transition.get("conflicting_record_id")
        if conflicting_id == target_id or conflicting_id not in evidence_ids:
            fail(f"{context}: contest must cite a distinct conflicting record")
    elif kind == "resolve_conflict":
        resolution_id = transition.get("resolution_evidence_id")
        if resolution_id not in evidence_ids:
            fail(f"{context}: conflict resolution evidence is not linked")
    elif kind == "supersede":
        replacement_id = transition.get("replacement_record_id")
        if replacement_id == target_id or replacement_id not in known_records:
            fail(f"{context}: replacement record is missing or self-referential")
        replacement_time = parse_time(
            known_records[replacement_id]["recorded_at"], f"{context}.replacement"
        )
        if replacement_time > event_time:
            fail(f"{context}: supersession cites a future replacement")


def lifecycle_states_as_of(
    records: dict[str, dict[str, Any]],
    events: list[dict[str, Any]],
    known_at: datetime,
    context: str,
) -> tuple[dict[str, str], set[tuple[str, str]], dict[str, str]]:
    """Replay lifecycle transitions available at the query knowledge-time."""
    states = {
        record_id: record.get("initial_state", "").lower()
        for record_id, record in records.items()
    }
    if any(state not in {"staged", "retained"} for state in states.values()):
        fail(f"{context}: initial_state must be staged or retained")

    active_conflicts: set[tuple[str, str]] = set()
    replacements: dict[str, str] = {}
    event_ids: set[str] = set()
    last_event_time: dict[str, datetime] = {}

    for index, event in enumerate(events):
        event_context = f"{context}.lifecycle_events[{index}]"
        event_id = event.get("event_id")
        if not isinstance(event_id, str) or not event_id.strip():
            fail(f"{event_context}: event_id is required")
        if event_id in event_ids:
            fail(f"{event_context}: duplicate event_id {event_id}")
        event_ids.add(event_id)

        target_id = event["target_record_id"]
        event_time = parse_time(event["recorded_at"], f"{event_context}.recorded_at")
        previous = last_event_time.get(target_id)
        if previous is not None and event_time < previous:
            fail(f"{event_context}: target lifecycle log is out of append order")
        last_event_time[target_id] = event_time
        transition = event["transition"]
        kind = transition["kind"]

        if event_time > known_at:
            continue

        current = states[target_id]
        if kind == "retain":
            if current != "staged":
                fail(f"{event_context}: retain is invalid from {current}")
            states[target_id] = "retained"
        elif kind == "contest":
            if current not in {"staged", "retained", "contested"}:
                fail(f"{event_context}: contest is invalid from {current}")
            conflict_id = transition["conflicting_record_id"]
            states[target_id] = "contested"
            active_conflicts.add(tuple(sorted((target_id, conflict_id))))
        elif kind == "resolve_conflict":
            if current != "contested":
                fail(f"{event_context}: resolve_conflict requires contested state")
            states[target_id] = "retained"
            active_conflicts = {
                pair for pair in active_conflicts if target_id not in pair
            }
        elif kind == "supersede":
            if current not in {"staged", "retained", "contested"}:
                fail(f"{event_context}: supersede is invalid from {current}")
            replacement_id = transition["replacement_record_id"]
            states[target_id] = "superseded"
            replacements[target_id] = replacement_id
            active_conflicts = {
                pair for pair in active_conflicts if target_id not in pair
            }
        elif kind == "retract":
            if current not in {"staged", "retained", "contested"}:
                fail(f"{event_context}: retract is invalid from {current}")
            states[target_id] = "retracted"
            active_conflicts = {
                pair for pair in active_conflicts if target_id not in pair
            }
        elif kind == "expire":
            if current not in {"staged", "retained", "contested"}:
                fail(f"{event_context}: expire is invalid from {current}")
            states[target_id] = "expired"
            active_conflicts = {
                pair for pair in active_conflicts if target_id not in pair
            }

    # A conflict is active only while both claims remain capable of being
    # current. A superseded/retracted/expired side cannot keep a live conflict.
    active_conflicts = {
        pair
        for pair in active_conflicts
        if states.get(pair[0]) in {"staged", "retained", "contested"}
        and states.get(pair[1]) in {"staged", "retained", "contested"}
    }
    return states, active_conflicts, replacements


def record_is_valid_at(
    record: dict[str, Any],
    valid_at: datetime,
    context: str,
) -> bool:
    interval = record["valid_time"]
    start = (
        parse_time(interval["valid_from"], f"{context}.valid_from")
        if interval.get("valid_from")
        else None
    )
    end = (
        parse_time(interval["valid_until"], f"{context}.valid_until")
        if interval.get("valid_until")
        else None
    )
    return not (
        (start is not None and start > valid_at)
        or (end is not None and valid_at >= end)
    )


def validate_query(
    query: dict[str, Any],
    known_records: dict[str, dict[str, Any]],
    lifecycle_events: list[dict[str, Any]],
    context: str,
) -> None:
    valid_at = parse_time(query.get("valid_at"), f"{context}.valid_at")
    known_at = parse_time(query.get("known_at"), f"{context}.known_at")
    expected = query.get("expected")
    if not isinstance(expected, dict):
        fail(f"{context}: expected result is missing")
    status = expected.get("status")
    if status not in ALLOWED_STATUSES:
        fail(f"{context}: unsupported expected status {status!r}")
    abstain = expected.get("abstain")
    if not isinstance(abstain, bool):
        fail(f"{context}: abstain must be boolean")
    if (status in {"unknown", "contested"}) != abstain:
        fail(f"{context}: unknown/contested status must require abstention")

    supports = expected.get("support_record_ids", [])
    evidence = expected.get("evidence_record_ids", [])
    conflicts = expected.get("conflict_record_ids", [])
    for field, values in (
        ("support_record_ids", supports),
        ("evidence_record_ids", evidence),
        ("conflict_record_ids", conflicts),
    ):
        require_string_list(values, f"{context}.{field}")
        for record_id in values:
            record = known_records.get(record_id)
            if record is None:
                fail(f"{context}: expected {field} references missing {record_id}")
            record_time = parse_time(record["recorded_at"], f"{context}.{record_id}")
            if record_time > known_at:
                fail(f"{context}: expected result leaks future knowledge {record_id}")
            if field != "conflict_record_ids" and not record_is_valid_at(
                record, valid_at, f"{context}.{record_id}"
            ):
                fail(f"{context}: expected record {record_id} is not valid at query time")

    states, active_conflicts, replacements = lifecycle_states_as_of(
        known_records, lifecycle_events, known_at, context
    )

    if status == "supported":
        if not supports or not evidence:
            fail(f"{context}: supported answers require claim and evidence IDs")
        for support_id in supports:
            support = known_records[support_id]
            state = states[support_id]
            if state in {"staged", "contested", "retracted", "expired"}:
                fail(f"{context}: {support_id} cannot support an answer from {state}")
            if state == "superseded":
                replacement_id = replacements.get(support_id)
                replacement = known_records.get(replacement_id or "")
                if replacement is None:
                    fail(f"{context}: superseded claim {support_id} has no replacement")
                if record_is_valid_at(
                    replacement, valid_at, f"{context}.{replacement_id}"
                ):
                    fail(
                        f"{context}: superseded claim {support_id} was replaced "
                        f"for this valid-time by {replacement_id}"
                    )
            payload = support["payload"]
            if payload.get("kind") != "meaning_hypothesis":
                fail(f"{context}: support_record_id {support_id} is not a claim")
            support_evidence = set(support["evidence_ids"])
            hypothesis = payload
            support_evidence.intersection_update(hypothesis["supporting_evidence"])
            if not support_evidence.intersection(evidence):
                fail(
                    f"{context}: support record {support_id} does not ground "
                    "any expected evidence_record_id"
                )
        for evidence_id in evidence:
            if known_records[evidence_id]["payload"].get("kind") != "observation":
                fail(f"{context}: evidence_record_id {evidence_id} is not an observation")
        if conflicts:
            fail(f"{context}: supported answer cannot also declare conflict_record_ids")
        for support_id in supports:
            if any(support_id in pair for pair in active_conflicts):
                fail(f"{context}: supported record {support_id} remains contested")

    elif status == "contested":
        if supports or evidence or len(conflicts) < 2:
            fail(f"{context}: contested answers require a conflict pair and no support")
        conflict_set = set(conflicts)
        matching = [
            pair
            for pair in active_conflicts
            if set(pair).issubset(conflict_set)
            and all(
                states.get(record_id) in {"staged", "retained", "contested"}
                and record_is_valid_at(
                    known_records[record_id],
                    valid_at,
                    f"{context}.{record_id}",
                )
                for record_id in pair
            )
            and all(
                parse_time(known_records[record_id]["recorded_at"], context) <= known_at
                for record_id in pair
            )
        ]
        if not matching:
            fail(f"{context}: expected contested status has no live conflict at known_at")

    elif status == "unknown":
        if supports or evidence or conflicts:
            fail(f"{context}: unknown answers must not claim support or conflicts")


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    raw_cases = CASES_PATH.read_bytes()
    digest = hashlib.sha256(raw_cases).hexdigest()
    expected_digest = manifest.get("files", {}).get("cases_sha256")
    if digest != expected_digest:
        fail(f"cases.jsonl SHA-256 mismatch: expected {expected_digest}, got {digest}")

    cases = [
        json.loads(line)
        for line in raw_cases.decode("utf-8").splitlines()
        if line.strip()
    ]
    if len(cases) != manifest["counts"]["scenarios"]:
        fail("scenario count does not match manifest")

    query_count = 0
    record_count = 0
    event_count = 0
    case_ids: set[str] = set()
    for case in cases:
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or case_id in case_ids:
            fail(f"missing or duplicate case_id {case_id!r}")
        case_ids.add(case_id)
        known_records: dict[str, dict[str, Any]] = {}
        for index, record in enumerate(case.get("records", [])):
            validate_record(record, known_records, f"{case_id}.records[{index}]")
            record_count += 1

        # Explicitly declared source-independence fixtures distinguish unique
        # upstream evidence from multiple relay copies of the same report.
        independence = case.get("source_independence")
        if independence is not None:
            correlated_ids = require_string_list(
                independence.get("correlated_report_record_ids"),
                f"{case_id}.source_independence.correlated_report_record_ids",
            )
            independent_ids = require_string_list(
                independence.get("independent_report_record_ids"),
                f"{case_id}.source_independence.independent_report_record_ids",
            )
            shared_source = independence.get("shared_upstream_source_id")
            if not isinstance(shared_source, str) or not shared_source:
                fail(f"{case_id}: shared_upstream_source_id is required")
            if len(correlated_ids) < 2 or not independent_ids:
                fail(
                    f"{case_id}: source-independence fixture needs a duplicate "
                    "group and an independent report"
                )

            for record_id in correlated_ids:
                record = known_records.get(record_id)
                if record is None or record["payload"].get("kind") != "observation":
                    fail(f"{case_id}: correlated source {record_id} is not an observation")
                upstream = record["payload"].get("environment", {}).get("upstream_source_id")
                if upstream != shared_source:
                    fail(f"{case_id}: correlated source {record_id} has a different upstream identity")

            independent_upstreams: set[str] = set()
            for record_id in independent_ids:
                record = known_records.get(record_id)
                if record is None or record["payload"].get("kind") != "observation":
                    fail(f"{case_id}: independent source {record_id} is not an observation")
                upstream = record["payload"].get("environment", {}).get("upstream_source_id")
                if not isinstance(upstream, str) or not upstream or upstream == shared_source:
                    fail(
                        f"{case_id}: independent source {record_id} does not "
                        "have an independent upstream identity"
                    )
                independent_upstreams.add(upstream)

            independent_count = 1 + len(independent_upstreams)
            expected_count = independence.get("expected_independent_source_count")
            if independent_count != expected_count:
                fail(
                    f"{case_id}: expected {expected_count} independent upstream sources, "
                    f"derived {independent_count}"
                )

        previous_event_time: datetime | None = None
        for index, event in enumerate(case.get("lifecycle_events", [])):
            context = f"{case_id}.lifecycle_events[{index}]"
            event_time = parse_time(event.get("recorded_at"), f"{context}.recorded_at")
            if previous_event_time is not None and event_time < previous_event_time:
                fail(f"{context}: lifecycle events are not in append order")
            previous_event_time = event_time
            validate_event(event, known_records, context)
            event_count += 1

        lifecycle_events = case.get("lifecycle_events", [])
        if lifecycle_events:
            # Validate the complete append-only log, including transitions
            # that happen after the final query in this fixture.
            latest_event_time = max(
                parse_time(event.get("recorded_at"), f"{case_id}.lifecycle_events")
                for event in lifecycle_events
            )
            lifecycle_states_as_of(
                known_records,
                lifecycle_events,
                latest_event_time,
                f"{case_id}.complete_lifecycle_log",
            )

        for index, query in enumerate(case.get("queries", [])):
            validate_query(
                query,
                known_records,
                lifecycle_events,
                f"{case_id}.queries[{index}]",
            )
            query_count += 1

    actual = {
        "scenarios": len(cases),
        "queries": query_count,
        "records": record_count,
        "lifecycle_events": event_count,
    }
    if actual != manifest["counts"]:
        fail(f"manifest counts mismatch: expected {manifest['counts']}, got {actual}")

    print(
        "PASS: "
        f"{actual['scenarios']} scenarios, {query_count} queries, "
        f"{record_count} records, {event_count} lifecycle events; "
        f"SHA-256 {digest}"
    )
    print(
        "Scope: fixture structure, chronology, lifecycle replay at query "
        "knowledge-time, source-lineage assertions, references, intervals and hash only."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValidationError, KeyError, TypeError, json.JSONDecodeError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        raise SystemExit(1)
