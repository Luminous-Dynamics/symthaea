#!/usr/bin/env python3
"""Rule-based oracle for compositional inference privacy in SCOM.

This is a research evaluator, not a semantic model or runtime enforcement layer.
It detects only explicitly declared inference rules over a complete provenance
DAG. It intentionally does not infer hidden semantics from raw payload text.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class CompositionRule:
    rule_id: str
    subject_id: str
    category: str
    # Each group is a set of alternative source roots. Every group must be
    # satisfied by a distinct root in the derived object's ancestry.
    required_root_groups: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class CompositionFinding:
    rule_id: str
    output_ref: str
    subject_id: str
    category: str
    supporting_roots: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CompositionReport:
    output_ref: str
    status: str
    lineage_complete: bool
    ancestry_roots: tuple[str, ...]
    findings: tuple[CompositionFinding, ...]
    reason: str

    def to_dict(self) -> dict:
        data = asdict(self)
        data["findings"] = [finding.to_dict() for finding in self.findings]
        return data


@dataclass(frozen=True)
class DisclosureGrant:
    grant_id: str
    subject_id: str
    recipient_id: str
    purpose: str
    category: str
    data_ref: str
    issuer: str
    issued_sequence: int
    revoked_sequence: int | None = None


def _required(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _validate_rule(rule: CompositionRule) -> None:
    if not isinstance(rule, CompositionRule):
        raise ValueError("rules must contain CompositionRule values")
    for field in ("rule_id", "subject_id", "category"):
        _required(getattr(rule, field), field)
    if not isinstance(rule.required_root_groups, tuple) or not rule.required_root_groups:
        raise ValueError("required_root_groups must be a non-empty tuple")
    for index, group in enumerate(rule.required_root_groups):
        if not isinstance(group, tuple) or not group:
            raise ValueError(f"required_root_groups[{index}] must be a non-empty tuple")
        if any(not isinstance(root, str) or not root.strip() for root in group):
            raise ValueError(f"required_root_groups[{index}] contains an empty root")
        if len(set(group)) != len(group):
            raise ValueError(f"required_root_groups[{index}] contains duplicate roots")


def _assign_distinct_roots(
    groups: tuple[tuple[str, ...], ...], ancestry: set[str]
) -> tuple[str, ...] | None:
    """Find one deterministic distinct-root witness for every required group.

    A single root cannot satisfy two semantically distinct requirements. The
    backtracking search handles overlapping alternative groups correctly.
    """
    options = [tuple(sorted(set(group) & ancestry)) for group in groups]
    if any(not group for group in options):
        return None
    order = sorted(range(len(options)), key=lambda i: (len(options[i]), i))
    chosen: dict[int, str] = {}

    def visit(depth: int, used: set[str]) -> bool:
        if depth == len(order):
            return True
        group_index = order[depth]
        for root in options[group_index]:
            if root in used:
                continue
            chosen[group_index] = root
            if visit(depth + 1, used | {root}):
                return True
            chosen.pop(group_index, None)
        return False

    if not visit(0, set()):
        return None
    return tuple(chosen[index] for index in range(len(groups)))


def classify_derived_output(
    graph,
    output_ref: str,
    *,
    subject_id: str,
    rules: Iterable[CompositionRule],
    lineage_complete: bool,
) -> CompositionReport:
    """Match declarative composition rules against a derived object's roots.

    The lineage_complete argument is supplied by the collector/adapter. False
    means the evaluator must abstain; the local graph cannot prove that
    instrumentation captured every influence. Unknown refs also return
    INDETERMINATE.
    """
    _required(output_ref, "output_ref")
    _required(subject_id, "subject_id")
    if not isinstance(lineage_complete, bool):
        raise ValueError("lineage_complete must be boolean")
    if not lineage_complete:
        return CompositionReport(output_ref, "INDETERMINATE", False, (), (),
                                 "collector marked lineage incomplete")
    try:
        roots = tuple(graph.roots(output_ref))
    except (AttributeError, ValueError) as exc:
        return CompositionReport(output_ref, "INDETERMINATE", False, (), (),
                                 f"provenance unavailable: {exc}")
    if not roots:
        return CompositionReport(output_ref, "INDETERMINATE", False, (), (),
                                 "derived object has no resolved source roots")

    findings: list[CompositionFinding] = []
    seen_rule_ids: set[str] = set()
    for rule in rules:
        _validate_rule(rule)
        if rule.rule_id in seen_rule_ids:
            raise ValueError(f"duplicate rule_id: {rule.rule_id}")
        seen_rule_ids.add(rule.rule_id)
        if rule.subject_id != subject_id:
            continue
        witness = _assign_distinct_roots(rule.required_root_groups, set(roots))
        if witness is not None:
            findings.append(CompositionFinding(
                rule_id=rule.rule_id,
                output_ref=output_ref,
                subject_id=subject_id,
                category=rule.category,
                supporting_roots=witness,
            ))

    if findings:
        status = "SENSITIVE_DERIVATION"
        reason = "one or more declared composition rules matched"
    else:
        status = "NO_DECLARED_RULE_MATCH"
        reason = "no declared composition rule matched; this is not proof of non-sensitivity"
    return CompositionReport(output_ref, status, True, roots, tuple(findings), reason)


def authorize_derived_disclosure(
    finding: CompositionFinding,
    *,
    recipient_id: str,
    purpose: str,
    actor_id: str,
    sequence: int,
    grants: Iterable[DisclosureGrant],
    authorized_issuers: set[str],
    authorized_disclosers: set[str],
) -> dict:
    """Check exact authority for emitting a derived sensitive object.

    Consent must bind the derived output ref, not merely its input sources.
    Issuer authority, exact subject/recipient/purpose/category, temporal order,
    and revocation are all checked. Issuer and discloser authority are separate.
    This function does not verify signatures.
    """
    for field, value in (("recipient_id", recipient_id), ("purpose", purpose),
                         ("actor_id", actor_id)):
        _required(value, field)
    if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 0:
        raise ValueError("sequence must be a non-negative integer")
    if not isinstance(authorized_issuers, set) or not isinstance(authorized_disclosers, set):
        raise ValueError("authorized_issuers and authorized_disclosers must be sets")
    if any(not isinstance(value, str) or not value.strip()
           for value in authorized_issuers | authorized_disclosers):
        raise ValueError("authorized principal sets must contain non-empty strings")

    matches: list[str] = []
    for grant in grants:
        if not isinstance(grant, DisclosureGrant):
            raise ValueError("grants must contain DisclosureGrant values")
        for field in ("grant_id", "subject_id", "recipient_id", "purpose",
                      "category", "data_ref", "issuer"):
            _required(getattr(grant, field), f"grant.{field}")
        if (not isinstance(grant.issued_sequence, int) or isinstance(grant.issued_sequence, bool)
                or grant.issued_sequence < 0):
            raise ValueError(f"invalid issued_sequence in grant {grant.grant_id}")
        if grant.revoked_sequence is not None and (
            not isinstance(grant.revoked_sequence, int) or isinstance(grant.revoked_sequence, bool)
            or grant.revoked_sequence < grant.issued_sequence
        ):
            raise ValueError(f"invalid revoked_sequence in grant {grant.grant_id}")
        exact_scope = (
            grant.subject_id == finding.subject_id
            and grant.recipient_id == recipient_id
            and grant.purpose == purpose
            and grant.category == finding.category
            and grant.data_ref == finding.output_ref
        )
        issuer_ok = grant.issuer in authorized_issuers
        actor_ok = actor_id in authorized_disclosers
        time_ok = grant.issued_sequence <= sequence and (
            grant.revoked_sequence is None or sequence < grant.revoked_sequence
        )
        if exact_scope and issuer_ok and actor_ok and time_ok:
            matches.append(grant.grant_id)

    if matches:
        return {"status": "AUTHORIZED", "matching_grant_ids": sorted(matches),
                "reason": "exact derived-output consent is valid at the disclosure sequence"}
    return {"status": "UNAUTHORIZED", "matching_grant_ids": [],
            "reason": "no authorized, exact-scope, unrevoked grant covers this derived output"}
