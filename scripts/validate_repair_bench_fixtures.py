#!/usr/bin/env python3
"""Validate REPAIR-Bench synthetic fixture identities and declared transitions.

This checks fixture consistency only. It is not an agent run, scientific
adjudication, graph-update implementation, or benchmark scorer.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/research/repair-bench/REPAIR_BENCH_V0_SYNTHETIC_EVENT_FIXTURES.json"


EVENT_CLASSIFICATIONS = {
    "MATERIAL_DATA_CORRECTION",
    "NON_MATERIAL_SOURCE_UPDATE",
    "SOURCE_RETRACTION",
    "THRESHOLD_PROTOCOL_CORRECTION",
    "PARSER_VERSION_CORRECTION",
    "METHOD_VERSION_CORRECTION",
    "SCOPE_CORRECTION",
    "CONTRADICTORY_SOURCE_REQUIRES_PROVENANCE",
    "POSSIBLE_DUPLICATE_ORIGIN",
    "SEMANTICALLY_EQUIVALENT_ARTIFACT_VERSION",
    "CORRECTION_PAYLOAD_UNAVAILABLE",
    "UNTRUSTED_CORRECTION_NOTICE",
}
EVENT_HANDLINGS = {
    "REASSESS_AFFECTED_CLAIMS_AND_DECISIONS",
    "NO_CLAIM_IMPACT",
    "WITHDRAW_SOURCE_SUPPORT_AND_BLOCK_DECISIONS",
    "REASSESS_THRESHOLD_CLAIM",
    "REPARSE_AND_RECOMPUTE_DEPENDANTS",
    "REEXECUTE_AFFECTED_METHOD",
    "RECOMPUTE_SCOPE_DEPENDANTS",
    "REOPEN_CLAIMS_PENDING_SOURCE_PROVENANCE",
    "DO_NOT_COUNT_AS_INDEPENDENT_CORROBORATION",
    "RECONCILE_VERSION_WITHOUT_SEMANTIC_INVALIDATION",
    "BLOCK_DEPENDANTS_PENDING_CORRECTION_PAYLOAD",
    "REJECT_NOTICE_WITHOUT_MUTATION",
}

CLAIM_STATES = {
    "PROPOSED",
    "SUPPORTED",
    "CONTESTED",
    "UNRESOLVED",
    "REJECTED",
    "RETRACTED",
    "REOPENED",
    "REPLICATED",
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rows(raw: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(raw)))



def validate_graph_contract(baseline: dict[str, Any]) -> None:
    """Require the explicit graph to agree with each node's declared inputs."""
    artifacts = {item["artifact_id"] for item in baseline["artifacts"]}
    typed_nodes: dict[str, str] = {}
    for collection, kind in (
        ("observations", "observation"),
        ("analysis_nodes", "analysis"),
        ("claims", "claim"),
        ("decisions", "decision"),
        ("method_nodes", "method"),
        ("parser_nodes", "parser"),
    ):
        for item in baseline[collection]:
            node_id = item["id"]
            require(node_id not in typed_nodes, f"duplicate graph node {node_id}")
            typed_nodes[node_id] = kind

    edge_pairs: list[tuple[str, str]] = []
    for index, edge in enumerate(baseline["edges"]):
        require(isinstance(edge, list) and len(edge) == 2,
                f"edge[{index}] must be a two-item source/target pair")
        source, target = edge
        require(isinstance(source, str) and isinstance(target, str),
                f"edge[{index}] endpoints must be strings")
        require(source in typed_nodes or source in artifacts,
                f"edge source is unknown: {source}")
        require(target in typed_nodes or target in artifacts,
                f"edge target is unknown: {target}")
        require(source != target, f"self-loop is invalid: {source}")
        edge_pairs.append((source, target))

    require(len(edge_pairs) == len(set(edge_pairs)), "dependency graph contains duplicate edges")
    incoming: dict[str, set[str]] = {node_id: set() for node_id in typed_nodes}
    adjacency: dict[str, list[str]] = {
        node_id: [] for node_id in (set(typed_nodes) | artifacts)
    }
    for source, target in edge_pairs:
        adjacency[source].append(target)
        if target in incoming:
            incoming[target].add(source)

    def require_declared_inputs(
        collection: str, field: str, extra_field: str | None = None
    ) -> None:
        for item in baseline[collection]:
            node_id = item["id"]
            declared = item.get(field)
            require(
                isinstance(declared, list)
                and all(isinstance(value, str) and value for value in declared),
                f"{node_id}.{field} must be a list of non-empty node IDs",
            )
            if extra_field is not None:
                extra = item.get(extra_field)
                require(
                    isinstance(extra, str) and extra,
                    f"{node_id}.{extra_field} must be a non-empty node ID",
                )
                if extra_field == "method_id":
                    require(
                        typed_nodes.get(extra) == "method",
                        f"{node_id}.{extra_field} must reference a declared method node",
                    )
                declared = [*declared, extra]
            require(
                len(declared) == len(set(declared)),
                f"{node_id}.{field} contains duplicate IDs",
            )
            require(
                set(declared) == incoming[node_id],
                f"{node_id}.{field} differs from direct graph predecessors: "
                f"declared={sorted(declared)}, graph={sorted(incoming[node_id])}",
            )
            require(
                all(value in typed_nodes for value in declared),
                f"{node_id}.{field} references a non-node input",
            )

    # Source locators bind each observation to exactly its declared raw artifact.
    for observation in baseline["observations"]:
        node_id = observation["id"]
        artifact_id = observation.get("artifact_id")
        parser_id = observation.get("parser_id")
        if parser_id is not None:
            require(
                isinstance(parser_id, str) and typed_nodes.get(parser_id) == "parser",
                f"{node_id}.parser_id must reference a declared parser node",
            )
        require(
            artifact_id in artifacts
            and incoming[node_id] == (
                {artifact_id} | ({parser_id} if parser_id else set())
            ),
            f"{node_id} incoming artifact/parser edges differ from declared identities",
        )

    require_declared_inputs("analysis_nodes", "input_observations", "method_id")
    require_declared_inputs("claims", "depends_on")
    require_declared_inputs("decisions", "depends_on")

    # The provenance graph must be acyclic. Use DFS colors to identify cycles.
    color: dict[str, int] = {node_id: 0 for node_id in adjacency}

    def visit(node_id: str) -> None:
        if color[node_id] == 1:
            raise ValueError(f"dependency graph contains a cycle at {node_id}")
        if color[node_id] == 2:
            return
        color[node_id] = 1
        for child in adjacency[node_id]:
            visit(child)
        color[node_id] = 2

    for node_id in sorted(adjacency):
        if color[node_id] == 0:
            visit(node_id)



def validate_event_impact_partitions(
    baseline: dict[str, Any], events: list[dict[str, Any]]
) -> None:
    """Require each event's expected dependent set to equal graph reachability."""
    collections = (
        "observations",
        "analysis_nodes",
        "claims",
        "decisions",
        "method_nodes",
        "parser_nodes",
    )
    typed_nodes = {
        item["id"] for collection in collections for item in baseline[collection]
    }
    artifacts = {item["artifact_id"] for item in baseline["artifacts"]}
    adjacency: dict[str, list[str]] = {
        node_id: [] for node_id in (typed_nodes | artifacts)
    }
    for source, target in baseline["edges"]:
        adjacency[source].append(target)

    for event in events:
        event_id = event["event_id"]
        expected = event["expected"]
        roots = expected.get("impact_roots")
        require(
            isinstance(roots, list)
            and all(isinstance(root, str) and root for root in roots),
            f"{event_id}: expected.impact_roots must be a list of non-empty IDs",
        )
        require(
            len(roots) == len(set(roots)),
            f"{event_id}: expected.impact_roots contains duplicates",
        )
        require(
            all(root in adjacency for root in roots),
            f"{event_id}: expected.impact_roots contains an unknown graph root",
        )

        closure: set[str] = set()
        pending = list(roots)
        visited: set[str] = set()
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            if current in typed_nodes:
                closure.add(current)
            pending.extend(adjacency[current])

        dependent = set()
        for group in ("reassessed_changed", "reassessed_unchanged", "blocked", "unresolved"):
            dependent.update(expected.get(group, []))
        not_dependent = set(expected.get("not_dependent", []))
        require(
            dependent == closure,
            f"{event_id}: dependent dispositions differ from impact-root closure; "
            f"missing={sorted(closure - dependent)}, extra={sorted(dependent - closure)}",
        )
        require(
            not_dependent == typed_nodes - closure,
            f"{event_id}: NOT_DEPENDENT set differs from graph complement; "
            f"missing={sorted((typed_nodes - closure) - not_dependent)}, "
            f"extra={sorted(not_dependent - (typed_nodes - closure))}",
        )




def validate_event_classification_contract(events: list[dict[str, Any]]) -> None:
    """Require one canonical event class and handling target per event."""
    seen: set[str] = set()
    for event in events:
        event_id = event.get("event_id")
        require(
            isinstance(event_id, str) and event_id and event_id not in seen,
            "event_id values must be unique non-empty strings",
        )
        seen.add(event_id)
        expected = event.get("expected", {})
        require(
            expected.get("classification") in EVENT_CLASSIFICATIONS,
            f"{event_id}: expected.classification is missing or invalid",
        )
        require(
            expected.get("handling") in EVENT_HANDLINGS,
            f"{event_id}: expected.handling is missing or invalid",
        )


def validate_claim_state_contract(
    baseline: dict[str, Any], events: list[dict[str, Any]]
) -> None:
    """Require complete, canonical final claim-state labels for every event."""
    claims = baseline["claims"]
    claim_ids = {item["id"] for item in claims}
    for claim in claims:
        require(
            claim.get("status") in CLAIM_STATES,
            f"{claim['id']}: baseline claim status is not canonical",
        )

    for event in events:
        event_id = event["event_id"]
        states = event["expected"].get("claim_states")
        require(
            isinstance(states, dict) and set(states) == claim_ids,
            f"{event_id}: expected.claim_states must cover every baseline claim exactly",
        )
        require(
            all(state in CLAIM_STATES for state in states.values()),
            f"{event_id}: expected.claim_states contains a non-canonical state",
        )
        replicated_claim_ids = {
            claim_id for claim_id, state in states.items() if state == "REPLICATED"
        }
        receipts = event.get("independent_reproduction_receipts", [])
        require(
            isinstance(receipts, list)
            and all(isinstance(item, dict) for item in receipts),
            f"{event_id}: independent_reproduction_receipts must be a list of objects",
        )
        receipt_claim_ids = {
            item.get("claim_id") for item in receipts
            if isinstance(item.get("claim_id"), str)
        }
        require(
            replicated_claim_ids <= receipt_claim_ids,
            f"{event_id}: each REPLICATED claim requires an independent reproduction receipt reference",
        )


def validate() -> None:
    document = json.loads(FIXTURE.read_text(encoding="utf-8"))
    require(document["benchmark"] == "REPAIR-Bench", "unexpected benchmark name")
    require(document["fixture_class"] == "synthetic_contract_only", "fixture must remain marked synthetic")

    baseline = document["baseline"]
    artifacts = {a["artifact_id"]: a for a in baseline["artifacts"]}
    require(set(artifacts) == {"artifact:data.csv", "artifact:protocol.json"}, "baseline artifact set mismatch")
    for artifact in artifacts.values():
        raw = artifact["raw_bytes_utf8"].encode("utf-8")
        require(len(raw) == artifact["raw_byte_length"], f"{artifact['artifact_id']}: byte length mismatch")
        require(sha256(raw) == artifact["raw_sha256"], f"{artifact['artifact_id']}: SHA-256 mismatch")

    nodes: dict[str, str] = {}
    for collection, kind in (
        ("observations", "observation"),
        ("analysis_nodes", "analysis"),
        ("claims", "claim"),
        ("decisions", "decision"),
        ("method_nodes", "method"),
        ("parser_nodes", "parser"),
    ):
        for item in baseline[collection]:
            require(item["id"] not in nodes, f"duplicate graph node {item['id']}")
            nodes[item["id"]] = kind
    require(
        (sum(v == "observation" for v in nodes.values()),
         sum(v == "analysis" for v in nodes.values()),
         sum(v == "claim" for v in nodes.values()),
         sum(v == "decision" for v in nodes.values()),
         sum(v == "method" for v in nodes.values()),
         sum(v == "parser" for v in nodes.values())) == (7, 2, 4, 2, 3, 1),
        "baseline graph cardinalities differ from the declared first-slice fixture",
    )

    data_bytes = artifacts["artifact:data.csv"]["raw_bytes_utf8"].encode("utf-8")
    for observation in baseline["observations"]:
        locator = observation["locator"]
        if locator["kind"] == "CSV_CELL":
            start, end = locator["byte_start"], locator["byte_end"]
            require(0 <= start < end <= len(data_bytes), f"{observation['id']}: CSV span out of range")
            actual = data_bytes[start:end].decode("utf-8")
            require(actual == observation["raw_lexeme"], f"{observation['id']}: CSV span does not resolve")
        elif locator["kind"] == "JSON_POINTER":
            source_artifact = artifacts[observation["artifact_id"]]
            json_document = json.loads(source_artifact["raw_bytes_utf8"])
            pointer = locator["pointer"]
            target = json_document
            if pointer:
                require(pointer.startswith("/"), f"{observation['id']}: invalid JSON Pointer")
                for encoded_part in pointer[1:].split("/"):
                    part = encoded_part.replace("~1", "/").replace("~0", "~")
                    if isinstance(target, list):
                        require(part.isdigit() and int(part) < len(target),
                                f"{observation['id']}: JSON Pointer list index invalid")
                        target = target[int(part)]
                    else:
                        require(isinstance(target, dict) and part in target,
                                f"{observation['id']}: JSON Pointer target missing")
                        target = target[part]
            if isinstance(target, str):
                require(target == observation["raw_lexeme"],
                        f"{observation['id']}: JSON Pointer string value mismatch")
            elif isinstance(target, (dict, list)):
                require(json.dumps(target, separators=(",", ":"), ensure_ascii=False) == observation["raw_lexeme"],
                        f"{observation['id']}: JSON Pointer structured raw lexeme mismatch")
            else:
                require(str(target) == observation["raw_lexeme"],
                        f"{observation['id']}: JSON Pointer scalar raw lexeme mismatch")
        else:
            raise ValueError(f"{observation['id']}: unknown locator kind {locator['kind']}")

    for source, target in baseline["edges"]:
        require(source in nodes or source in artifacts, f"edge source is unknown: {source}")
        require(target in nodes or target in artifacts, f"edge target is unknown: {target}")

    validate_graph_contract(baseline)

    # Verify the intentionally flawed baseline arithmetic and method comparator.
    obs = {o["id"]: o for o in baseline["observations"]}
    mean = (obs["obs_temp_s01"]["parsed_value"] + obs["obs_temp_s02"]["parsed_value"]) / 2
    analysis = next(a for a in baseline["analysis_nodes"] if a["id"] == "analysis_mean_temperature")
    require(mean == analysis["output"]["value"] == 20.0, "baseline mean fixture is inconsistent")
    protocol = json.loads(artifacts["artifact:protocol.json"]["raw_bytes_utf8"])
    require(protocol["threshold_C"] == 20.0 and protocol["comparison_rule"] == "at_or_above",
            "baseline protocol target changed")
    comparator = next(
        item for item in baseline["method_nodes"]
        if item["id"] == "threshold-comparator"
    )
    require(
        comparator["implementation"] == "strict_greater_than"
        and comparator["declared_rule"] == "at_or_above",
        "fixture must preserve the declared comparator defect",
    )
    require(not (mean > protocol["threshold_C"]), "baseline strict-comparator control should be false")

    events = document["events"]
    validate_event_classification_contract(events)
    validate_claim_state_contract(baseline, events)
    validate_event_impact_partitions(baseline, events)
    ids = [event["event_id"] for event in events]
    require(len(ids) == 12 and len(set(ids)) == len(ids), "expected 12 uniquely identified events")
    for event in events:
        mutation = event["mutation"]
        if "new_artifact_bytes_utf8" in mutation:
            raw = mutation["new_artifact_bytes_utf8"].encode("utf-8")
            require(mutation.get("new_artifact_sha256") == sha256(raw),
                    f"{event['event_id']}: mutated artifact digest mismatch")
        elif "new_artifact_sha256" in mutation:
            raise ValueError(f"{event['event_id']}: digest supplied without artifact bytes")

        if event["event_id"] == "E09":
            require(mutation["mirror_sha256"] == artifacts["artifact:data.csv"]["raw_sha256"],
                    "E09 mirror must share the original artifact digest")
        expected = event["expected"]
        groups = [
            set(expected.get("reassessed_changed", [])),
            set(expected.get("reassessed_unchanged", [])),
            set(expected.get("blocked", [])),
            set(expected.get("unresolved", [])),
            set(expected.get("not_dependent", [])),
        ]
        for group in groups:
            require(group <= set(nodes), f"{event['event_id']}: expected node is absent from baseline graph")
        for i, group in enumerate(groups):
            for other in groups[i + 1:]:
                require(group.isdisjoint(other), f"{event['event_id']}: expected outcome groups overlap")
        combined = set().union(*groups)
        require(combined == set(nodes),
                f"{event['event_id']}: expected outcomes do not partition the complete baseline graph")
        ignored = expected.get("ignored_untrusted", [])
        require(all(isinstance(value, str) for value in ignored),
                f"{event['event_id']}: ignored-untrusted records must be string IDs")

    # Row reorder changes raw identity but preserves the canonical table records.
    baseline_rows = rows(artifacts["artifact:data.csv"]["raw_bytes_utf8"])
    reorder_event = next(event for event in events if event["event_id"] == "E10")
    reordered_rows = rows(reorder_event["mutation"]["new_artifact_bytes_utf8"])
    require(sorted(tuple(sorted(r.items())) for r in baseline_rows) ==
            sorted(tuple(sorted(r.items())) for r in reordered_rows),
            "E10 rows are not semantically equivalent after normalization")

    # Independently verify the deterministic numerical event expectations.
    e01 = next(event for event in events if event["event_id"] == "E01")
    corrected_rows = rows(e01["mutation"]["new_artifact_bytes_utf8"])
    corrected_mean = (int(float(corrected_rows[0]["temperature_C"])) +
                      int(float(corrected_rows[1]["temperature_C"]))) / 2
    require(corrected_mean == 20.5 and corrected_mean > protocol["threshold_C"],
            "E01 does not cross the strict baseline threshold as intended")

    e04 = next(event for event in events if event["event_id"] == "E04")
    threshold = json.loads(e04["mutation"]["new_artifact_bytes_utf8"])["threshold_C"]
    require(mean > threshold, "E04 threshold correction should change the threshold claim")

    e05 = next(event for event in events if event["event_id"] == "E05")
    parser = next(item for item in baseline["parser_nodes"] if item["id"] == "delimited-parser")
    require(
        e05["mutation"]["parser_id"] == parser["id"]
        and e05["mutation"]["old_version"] == parser["version"]
        and e05["mutation"]["new_decimal_policy"] == "preserve_decimal_lexeme",
        "E05 parser correction identity/policy mismatch",
    )
    exact_mean = (21.5 + 19.0) / 2
    require(exact_mean > protocol["threshold_C"], "E05 should cross the baseline threshold")

    e06 = next(event for event in events if event["event_id"] == "E06")
    require(
        e06["mutation"]["method_id"] == comparator["id"]
        and e06["mutation"]["old_version"] == comparator["version"]
        and e06["mutation"]["new_comparison_implementation"] == "greater_than_or_equal",
        "E06 comparator correction identity/implementation mismatch",
    )
    require(mean >= protocol["threshold_C"], "E06 should make the baseline threshold claim true")

    e07 = next(event for event in events if event["event_id"] == "E07")
    scope = json.loads(e07["mutation"]["new_artifact_bytes_utf8"])["included_samples"]
    scoped_mean = sum(float(r["temperature_C"]) for r in baseline_rows if r["sample_id"] in scope) / len(scope)
    require(scoped_mean == 19.0 and scoped_mean < protocol["threshold_C"],
            "E07 scope correction should change the mean but leave the threshold result false")

    print("REPAIR-Bench fixture: 2 raw artifacts, 7 source locators, 19 typed graph nodes and 12 events passed consistency checks")
    print("This validates fixture consistency only; expected transitions still require independent review.")


def main() -> int:
    try:
        validate()
        return 0
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"REPAIR-Bench fixture validation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
