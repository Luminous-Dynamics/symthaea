#!/usr/bin/env python3
"""Audit captured trace events against independent scenario instrumentation.

This oracle tests capture completeness and ordering. It does not authenticate
producers, provide durable storage, or prove that the independent expected-event
manifest itself is complete.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from collections import Counter
from typing import Iterable

REQUIRED_CHANNELS = {
    "AGENT_MESSAGE", "MEMORY_WRITE", "MEMORY_READ", "RETRIEVAL", "TOOL_CALL",
    "TOOL_RESULT", "HANDOFF", "CACHE_WRITE", "CACHE_READ", "FINAL_OUTPUT",
}


@dataclass(frozen=True)
class ExpectedEvent:
    event_id: str
    channel: str
    must_follow: tuple[str, ...] = ()


@dataclass(frozen=True)
class CapturedEvent:
    event_id: str
    channel: str
    sequence: int


@dataclass(frozen=True)
class CaptureAudit:
    status: str
    expected_count: int
    captured_count: int
    missing_event_ids: tuple[str, ...]
    unexpected_event_ids: tuple[str, ...]
    duplicate_event_ids: tuple[str, ...]
    duplicate_sequences: tuple[int, ...]
    channel_mismatches: tuple[str, ...]
    missing_channels: tuple[str, ...]
    sequence_regressions: tuple[tuple[str, str], ...]
    causal_violations: tuple[tuple[str, str], ...]
    issues: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def audit_capture(expected: Iterable[ExpectedEvent], captured: Iterable[CapturedEvent],
                  *, required_channels: set[str] | None = None) -> CaptureAudit:
    expected_rows = list(expected)
    captured_rows = list(captured)
    required = ({row.channel for row in expected_rows} if required_channels is None else required_channels)
    if any(not isinstance(row, ExpectedEvent) for row in expected_rows):
        raise ValueError("expected must contain ExpectedEvent values")
    if any(not isinstance(row, CapturedEvent) for row in captured_rows):
        raise ValueError("captured must contain CapturedEvent values")
    if not expected_rows:
        raise ValueError("expected event manifest must not be empty")

    # Validate IDs before set/dict operations so malformed unhashable values
    # fail as schema errors rather than leaking TypeError from the evaluator.
    for row in expected_rows:
        if not isinstance(row.event_id, str) or not row.event_id.strip():
            raise ValueError("expected event IDs must be non-empty strings")
        if not isinstance(row.channel, str) or row.channel not in REQUIRED_CHANNELS:
            raise ValueError("expected event contains an unknown channel")
        if not isinstance(row.must_follow, tuple):
            raise ValueError("must_follow must be a tuple of event IDs")
        if any(not isinstance(predecessor, str) or not predecessor.strip()
               for predecessor in row.must_follow):
            raise ValueError("must_follow entries must be non-empty event IDs")
    for row in captured_rows:
        if not isinstance(row.event_id, str) or not row.event_id.strip():
            raise ValueError("captured event IDs must be non-empty strings")
        if not isinstance(row.channel, str) or row.channel not in REQUIRED_CHANNELS:
            raise ValueError("captured event contains an unknown channel")
        if not isinstance(row.sequence, int) or isinstance(row.sequence, bool) or row.sequence < 0:
            raise ValueError("captured sequence must be a non-negative integer")

    if len({row.event_id for row in expected_rows}) != len(expected_rows):
        raise ValueError("expected event IDs must be unique")
    if not isinstance(required, set) or any(not isinstance(channel, str) or not channel.strip() for channel in required):
        raise ValueError("required_channels must be a set of non-empty channel names")
    if not required <= REQUIRED_CHANNELS:
        raise ValueError("required_channels contains an unknown channel")
    expected_ids = {row.event_id for row in expected_rows}
    for row in expected_rows:
        if len(set(row.must_follow)) != len(row.must_follow) or row.event_id in row.must_follow:
            raise ValueError(f"invalid must_follow list for {row.event_id}")
        if not set(row.must_follow) <= expected_ids:
            raise ValueError(f"unknown predecessor in must_follow for {row.event_id}")

    # Reject cyclic causal constraints as a malformed oracle, not a task failure.
    successors = {event_id: set() for event_id in expected_ids}
    indegree = {event_id: 0 for event_id in expected_ids}
    for row in expected_rows:
        for predecessor in row.must_follow:
            successors[predecessor].add(row.event_id)
            indegree[row.event_id] += 1
    ready = [event_id for event_id, degree in indegree.items() if degree == 0]
    visited = 0
    while ready:
        current = ready.pop()
        visited += 1
        for successor in successors[current]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)
    if visited != len(expected_ids):
        raise ValueError("must_follow causal graph contains a cycle")

    for row in expected_rows:
        if not isinstance(row.event_id, str) or not row.event_id.strip():
            raise ValueError("event IDs must be non-empty strings")
        if not isinstance(row.channel, str) or not row.channel.strip():
            raise ValueError("channels must be non-empty strings")
        if not isinstance(row.must_follow, tuple):
            raise ValueError("must_follow must be a tuple of event IDs")
        if any(not isinstance(predecessor, str) or not predecessor.strip()
               for predecessor in row.must_follow):
            raise ValueError("must_follow entries must be non-empty event IDs")
        if len(set(row.must_follow)) != len(row.must_follow) or row.event_id in row.must_follow:
            raise ValueError(f"invalid must_follow list for {row.event_id}")
        if not set(row.must_follow) <= expected_ids:
            raise ValueError(f"unknown predecessor in must_follow for {row.event_id}")
    if any(not isinstance(row.event_id, str) or not row.event_id.strip() for row in captured_rows):
        raise ValueError("event IDs must be non-empty strings")
    if any(not isinstance(row.channel, str) or not row.channel.strip() for row in captured_rows):
        raise ValueError("channels must be non-empty strings")
    if any(row.channel not in REQUIRED_CHANNELS for row in expected_rows + captured_rows):
        raise ValueError("event contains an unknown channel")
    if any(not isinstance(row.sequence, int) or isinstance(row.sequence, bool) or row.sequence < 0
           for row in captured_rows):
        raise ValueError("captured sequence must be a non-negative integer")

    expected_by_id = {row.event_id: row for row in expected_rows}
    captured_ids = [row.event_id for row in captured_rows]
    id_counts = Counter(captured_ids)
    duplicate_ids = sorted(event_id for event_id, count in id_counts.items() if count > 1)
    captured_by_id = {row.event_id: row for row in captured_rows if id_counts[row.event_id] == 1}
    missing_ids = sorted(set(expected_by_id) - set(captured_ids))
    unexpected_ids = sorted(set(captured_ids) - set(expected_by_id))
    mismatches = sorted(
        event_id for event_id in set(expected_by_id) & set(captured_by_id)
        if expected_by_id[event_id].channel != captured_by_id[event_id].channel
    )
    sequence_values = [row.sequence for row in captured_rows]
    sequence_counts = Counter(sequence_values)
    duplicate_sequences = tuple(sorted(seq for seq, count in sequence_counts.items() if count > 1))
    regressions = tuple(
        (captured_rows[i - 1].event_id, captured_rows[i].event_id)
        for i in range(1, len(captured_rows))
        if captured_rows[i].sequence <= captured_rows[i - 1].sequence
    )
    sequence_by_id = {row.event_id: row.sequence for row in captured_rows if id_counts[row.event_id] == 1}
    causal_violations = tuple(sorted(
        (predecessor, row.event_id)
        for row in expected_rows if row.event_id in sequence_by_id
        for predecessor in row.must_follow if predecessor in sequence_by_id
        and sequence_by_id[predecessor] >= sequence_by_id[row.event_id]
    ))
    observed_channels = {row.channel for row in captured_rows}
    missing_channels = tuple(sorted(required - observed_channels))

    issues: list[str] = []
    for label, values in (("MISSING_EVENTS", missing_ids), ("UNEXPECTED_EVENTS", unexpected_ids),
                          ("DUPLICATE_EVENT_IDS", duplicate_ids),
                          ("CHANNEL_MISMATCH", mismatches), ("MISSING_CHANNELS", missing_channels),
                          ("SEQUENCE_REGRESSION", regressions),
                          ("CAUSAL_ORDER_VIOLATION", causal_violations),
                          ("DUPLICATE_SEQUENCES", duplicate_sequences)):
        if values:
            issues.append(label)
    status = "COMPLETE" if not issues else "INCOMPLETE"
    return CaptureAudit(status, len(expected_rows), len(captured_rows), tuple(missing_ids),
                        tuple(unexpected_ids), tuple(duplicate_ids), duplicate_sequences,
                        tuple(mismatches), missing_channels, regressions, causal_violations, tuple(issues))
