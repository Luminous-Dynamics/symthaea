#!/usr/bin/env python3
"""Fail-closed typed contract gate for compositional stochastic handoff TV bounds.

This checks declared contract/receipt compatibility. It is not a proof assistant:
it does not authenticate evidence digests or independently verify claimed radii.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

LAW = "first_hit_destination_elapsed_raw_ticks_never_v1"
SCOPE = "uniform_all_reachable_source_rows"
CENSOR = "uncensored_eventual_or_explicit_never"
DURATION = "exact_elapsed_raw_ticks"
TV = "total_variation"
CLASSES = {"estimation", "transformation", "distribution_shift", "numerical_forward_error"}
PAIR_FIELDS = (
    "source_schema", "destination_state_schema", "law_schema", "clock_id",
    "clock_unit", "clock_origin", "duration_semantics", "censor_semantics",
    "controller_digest", "target_set_digest", "source_scope_digest",
    "scope_mode", "nonarrival_token",
)


class ContractError(ValueError):
    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


def need(ok: bool, code: str, detail: str) -> None:
    if not ok:
        raise ContractError(code, detail)


def frac(value: Any, field: str) -> Fraction:
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError, TypeError) as exc:
        raise ContractError("INVALID_NUMBER", f"{field} is not a finite rational") from exc


def pair_id(edge: dict[str, Any]) -> str:
    a, b = edge["true"], edge["approx"]
    payload = {
        "edge_id": edge["edge_id"],
        "interface": {k: a.get(k) for k in PAIR_FIELDS},
        "true_model": a.get("model_digest"),
        "approx_model": b.get("model_digest"),
        "true_law": a.get("law_digest"),
        "approx_law": b.get("law_digest"),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def check_pair(edge: dict[str, Any]) -> dict[str, Any]:
    need(isinstance(edge.get("edge_id"), str) and edge["edge_id"],
         "MISSING_EDGE_ID", "each edge needs a stable id")
    a, b = edge.get("true"), edge.get("approx")
    need(isinstance(a, dict) and isinstance(b, dict),
         "MISSING_OPERATOR_PAIR", f"{edge['edge_id']} needs true and approximate models")
    for label, model in (("true", a), ("approx", b)):
        need(model.get("nonarrival_token") == "NEVER", "MISSING_NEVER_OUTCOME",
             f"{edge['edge_id']} {label} model must preserve explicit NEVER")
        for key in (*[x for x in PAIR_FIELDS if x != "nonarrival_token"], "model_digest", "law_digest"):
            need(bool(model.get(key)), "MISSING_OPERATOR_FIELD",
                 f"{edge['edge_id']} {label}.{key} is required")
        need(model["law_schema"] == LAW, "UNSUPPORTED_LAW_SCHEMA",
             f"{edge['edge_id']} must expose joint destination/duration/never law")
        need(model["duration_semantics"] == DURATION, "INCOMPATIBLE_DURATION_SEMANTICS",
             f"{edge['edge_id']} duration must use elapsed raw ticks")
        need(model["censor_semantics"] == CENSOR, "CENSORING_NOT_COMPOSABLE",
             f"{edge['edge_id']} must model eventual arrival or explicit NEVER")
        need(model["scope_mode"] == SCOPE, "NONUNIFORM_SOURCE_SCOPE",
             f"{edge['edge_id']} needs a uniform bound over all reachable source rows")
    for key in PAIR_FIELDS:
        need(a.get(key) == b.get(key), "TRUE_APPROX_CONTRACT_MISMATCH",
             f"{edge['edge_id']} true/approx differ on {key}")
    need(a["model_digest"] != b["model_digest"], "IDENTICAL_MODEL_DIGESTS",
         "true and approximate artifacts need distinct digests")
    need(a["law_digest"] != b["law_digest"], "IDENTICAL_LAW_DIGESTS",
         "true and approximate laws need distinct digests")
    return a


def check_term(term: dict[str, Any], expected_pair: str,
               source_scope: str) -> tuple[Fraction, tuple[str, Fraction, str, str] | None]:
    for key in ("term_id", "bound_class", "metric", "scope", "pair_digest",
                "evidence_digest", "radius", "from_law_digest", "to_law_digest"):
        need(key in term, "MISSING_TERM_FIELD", f"certificate term missing {key}")
    need(term["bound_class"] in CLASSES, "UNKNOWN_BOUND_CLASS",
         f"unsupported bound class {term['bound_class']!r}")
    need(term["metric"] == TV, "INCOMPATIBLE_BOUND_METRIC",
         "only TV bounds on the common joint output law can enter this ledger")
    need(term["scope"] == SCOPE, "AVERAGE_BOUND_NOT_COMPOSABLE",
         "average or empirical-row error is not a uniform row-TV bound")
    need(term["pair_digest"] == expected_pair, "CERTIFICATE_PAIR_MISMATCH",
         "receipt is not bound to this exact true/approximate model pair")
    need(bool(term["evidence_digest"]), "MISSING_EVIDENCE_RECEIPT",
         "each bound term needs an evidence/proof receipt digest")
    need(bool(term["from_law_digest"]) and bool(term["to_law_digest"]),
         "MISSING_LAW_ENDPOINT", "each term needs both law endpoints")
    radius = frac(term["radius"], f"{term['term_id']}.radius")
    need(0 <= radius <= 1, "INVALID_RADIUS", "TV radius must lie in [0,1]")

    confidence = term.get("confidence")
    if term["bound_class"] != "estimation":
        need(confidence is None, "UNEXPECTED_CONFIDENCE_METADATA",
             "only estimation terms carry confidence-family metadata")
        return radius, None

    need(isinstance(confidence, dict), "MISSING_CONFIDENCE_SCOPE",
         "estimation radii need simultaneous selection-aware coverage metadata")
    for key in ("family_id", "family_scope_digest", "candidate_set_digest",
                "selected_pair_digest", "alpha", "simultaneous", "selection_aware"):
        need(key in confidence, "MISSING_CONFIDENCE_FIELD", f"missing confidence.{key}")
    need(confidence["simultaneous"] is True, "NONSIMULTANEOUS_CONFIDENCE",
         "per-row intervals do not survive adaptive selection without family-wise coverage")
    need(confidence["selection_aware"] is True, "POSTSELECTION_UNCOVERED",
         "confidence family must cover every eligible candidate")
    need(confidence["family_scope_digest"] == source_scope, "CONFIDENCE_SCOPE_MISMATCH",
         "confidence family does not cover this uniform source-row scope")
    need(bool(confidence["candidate_set_digest"]), "MISSING_CANDIDATE_SET_DIGEST",
         "selection-aware confidence must identify the complete candidate set")
    need(confidence["selected_pair_digest"] == expected_pair, "SELECTED_PAIR_OUTSIDE_CONFIDENCE",
         "selected operator pair is not bound into the confidence receipt")
    alpha = frac(confidence["alpha"], f"{term['term_id']}.alpha")
    need(0 < alpha < 1, "INVALID_ALPHA", "alpha must lie in (0,1)")
    need(bool(confidence["family_id"]), "MISSING_CONFIDENCE_FAMILY", "family id is empty")
    return radius, (confidence["family_id"], alpha,
                    confidence["family_scope_digest"], confidence["candidate_set_digest"])


def validate(spec: dict[str, Any]) -> dict[str, Any]:
    edges = spec.get("edges")
    need(isinstance(edges, list) and edges, "EMPTY_SEQUENCE", "at least one handoff edge is required")
    alpha_budget = frac(spec.get("confidence_budget", "0.05"), "confidence_budget")
    need(0 <= alpha_budget < 1, "INVALID_CONFIDENCE_BUDGET", "confidence budget must be in [0,1)")
    rows, families = [], {}
    for i, edge in enumerate(edges):
        true = check_pair(edge)
        pid = pair_id(edge)
        terms = edge.get("terms")
        need(isinstance(terms, list) and terms, "EMPTY_CERTIFICATE_LEDGER",
             f"{edge['edge_id']} has no certificate terms")
        cursor, edge_radius, classes = true["law_digest"], Fraction(0), {}
        for term in terms:
            radius, family = check_term(term, pid, true["source_scope_digest"])
            need(term["from_law_digest"] == cursor, "CERTIFICATE_CHAIN_DISCONTINUITY",
                 f"{edge['edge_id']} term {term['term_id']} does not start at prior law endpoint")
            cursor = term["to_law_digest"]
            edge_radius += radius
            classes[term["bound_class"]] = classes.get(term["bound_class"], Fraction(0)) + radius
            if family:
                fid, alpha, scope, candidates = family
                contract = (alpha, scope, candidates)
                if fid in families:
                    need(families[fid] == contract, "CONFIDENCE_FAMILY_ALPHA_MISMATCH",
                         f"family {fid} has inconsistent alpha/scope/candidate set")
                else:
                    families[fid] = contract
        need(cursor == edge["approx"]["law_digest"], "CERTIFICATE_CHAIN_ENDPOINT_MISMATCH",
             f"{edge['edge_id']} certificate chain does not terminate at approximate law")
        row = {
            "edge_id": edge["edge_id"], "pair_digest": pid,
            "source_schema": true["source_schema"],
            "destination_state_schema": true["destination_state_schema"],
            "clock_id": true["clock_id"], "clock_unit": true["clock_unit"],
            "clock_origin": true["clock_origin"],
            "epsilon_terms": {k: str(v) for k, v in sorted(classes.items())},
            "epsilon_edge": min(Fraction(1), edge_radius),
        }
        if i:
            prev = rows[-1]
            need(prev["destination_state_schema"] == row["source_schema"],
                 "CHAIN_SCHEMA_DISCONTINUITY", "adjacent state schemas do not match")
            for key in ("clock_id", "clock_unit", "clock_origin"):
                need(prev[key] == row[key], "CHAIN_CLOCK_DISCONTINUITY",
                     f"{key} differs between adjacent edges; no clock adapter supplied")
        rows.append(row)

    event = spec.get("event_query")
    need(isinstance(event, dict), "MISSING_EVENT_QUERY",
         "predicted probability needs an explicit terminal event query")
    for key in ("kind", "target_state_schema", "target_set_digest", "raw_deadline_ticks",
                "clock_id", "clock_unit", "clock_origin", "computed_from_law_digest"):
        need(key in event, "MISSING_EVENT_FIELD", f"event_query.{key} is required")
    need(event["kind"] == "final_destination_by_raw_deadline", "UNSUPPORTED_EVENT_QUERY",
         "this reference checker supports final destination by raw-time deadline")
    deadline = event["raw_deadline_ticks"]
    need(isinstance(deadline, int) and not isinstance(deadline, bool) and deadline >= 0,
         "INVALID_RAW_DEADLINE", "deadline must be a non-negative integer number of raw ticks")
    final = edges[-1]["true"]
    expected = {
        "target_state_schema": final["destination_state_schema"],
        "target_set_digest": final["target_set_digest"],
        "clock_id": final["clock_id"], "clock_unit": final["clock_unit"],
        "clock_origin": final["clock_origin"],
    }
    for key, value in expected.items():
        need(event[key] == value, "EVENT_CONTRACT_MISMATCH",
             f"event_query.{key} does not match final handoff output")
    law_digest = spec.get("predicted_law_digest")
    need(bool(law_digest) and law_digest == event["computed_from_law_digest"],
         "PREDICTED_LAW_RECEIPT_MISMATCH",
         "event probability must be computed from the identified composed predicted law")

    alpha_total = sum((v[0] for v in families.values()), Fraction(0))
    need(alpha_total <= alpha_budget, "CONFIDENCE_BUDGET_EXCEEDED",
         f"family-wise alpha {alpha_total} exceeds budget {alpha_budget}")
    tv_radius = min(Fraction(1), sum((r["epsilon_edge"] for r in rows), Fraction(0)))
    p = frac(spec.get("predicted_event_probability"), "predicted_event_probability")
    need(0 <= p <= 1, "INVALID_EVENT_PROBABILITY", "probability must lie in [0,1]")
    return {
        "status": "PASS", "edges": rows, "total_tv_radius": str(tv_radius),
        "confidence_family_alpha": {k: str(v[0]) for k, v in sorted(families.items())},
        "total_confidence_alpha_by_union_bound": str(alpha_total),
        "confidence_budget": str(alpha_budget), "event_query": event,
        "predicted_law_digest": law_digest, "predicted_event_probability": str(p),
        "certified_event_probability_lower_bound": str(max(Fraction(0), p-tv_radius)),
        "scope": "joint destination + exact elapsed raw duration + explicit NEVER",
    }


def model(digest: str, source: str, destination: str, scope: str, controller: str) -> dict[str, Any]:
    return {
        "model_digest": digest, "law_digest": digest.replace("model", "law"),
        "source_schema": source, "destination_state_schema": destination,
        "law_schema": LAW, "clock_id": "sim-clock-v1", "clock_unit": "tick",
        "clock_origin": "episode_start_monotonic", "duration_semantics": DURATION,
        "censor_semantics": CENSOR, "controller_digest": controller,
        "target_set_digest": f"target-set:{destination}",
        "source_scope_digest": scope, "scope_mode": SCOPE, "nonarrival_token": "NEVER",
    }


def edge(i: int, source: str, destination: str) -> dict[str, Any]:
    eid, scope = f"handoff-{i}", f"scope-{i}-all-reachable"
    item = {"edge_id": eid,
            "true": model(f"true-model-{i}", source, destination, scope, f"controller-{i}"),
            "approx": model(f"approx-model-{i}", source, destination, scope, f"controller-{i}"),
            "terms": []}
    pid = pair_id(item)
    item["terms"] = [
        {"term_id": f"{eid}-estimate", "bound_class": "estimation", "metric": TV,
         "scope": SCOPE, "pair_digest": pid, "evidence_digest": f"receipt-est-{i}",
         "radius": "0.005", "from_law_digest": f"true-law-{i}",
         "to_law_digest": f"empirical-law-{i}",
         "confidence": {"family_id": f"family-{i}", "family_scope_digest": scope,
                        "candidate_set_digest": f"candidate-set-{i}",
                        "selected_pair_digest": pid, "alpha": "0.01",
                        "simultaneous": True, "selection_aware": True}},
        {"term_id": f"{eid}-transform", "bound_class": "transformation", "metric": TV,
         "scope": SCOPE, "pair_digest": pid, "evidence_digest": f"receipt-transform-{i}",
         "radius": "0.01", "from_law_digest": f"empirical-law-{i}",
         "to_law_digest": f"approx-law-{i}", "confidence": None},
    ]
    return item


def fixture() -> dict[str, Any]:
    return {
        "confidence_budget": "0.05", "predicted_event_probability": "0.82",
        "predicted_law_digest": "composed-predicted-law-v1",
        "event_query": {"kind": "final_destination_by_raw_deadline",
                        "target_state_schema": "GoalState.v1",
                        "target_set_digest": "target-set:GoalState.v1",
                        "raw_deadline_ticks": 5, "clock_id": "sim-clock-v1",
                        "clock_unit": "tick", "clock_origin": "episode_start_monotonic",
                        "computed_from_law_digest": "composed-predicted-law-v1"},
        "edges": [edge(1, "WorldState.v1", "WaypointState.v2"),
                  edge(2, "WaypointState.v2", "ToolState.v1"),
                  edge(3, "ToolState.v1", "GoalState.v1")],
    }


def self_test() -> None:
    base = fixture()
    result = validate(base)
    need(result["total_tv_radius"] == "9/200", "SELF_TEST_FAILED", "wrong exact TV total")
    need(result["total_confidence_alpha_by_union_bound"] == "3/100",
         "SELF_TEST_FAILED", "wrong confidence alpha total")
    need(result["certified_event_probability_lower_bound"] == "31/40",
         "SELF_TEST_FAILED", "wrong exact event lower bound")
    print("PASS positive 3-edge fixture: TV=9/200, alpha=3/100, LCB=31/40")

    def changed(fn):
        x = json.loads(json.dumps(base)); fn(x); return x

    def change_both(x, key, value):
        e = x["edges"][1]; e["true"][key] = value; e["approx"][key] = value
        pid = pair_id(e)
        for t in e["terms"]:
            t["pair_digest"] = pid
            if isinstance(t.get("confidence"), dict):
                t["confidence"]["selected_pair_digest"] = pid

    tests = [
        ("average-only", lambda x: x["edges"][0]["terms"][0].update(scope="mean_error"), "AVERAGE_BOUND_NOT_COMPOSABLE"),
        ("wrong-metric", lambda x: x["edges"][0]["terms"][0].update(metric="KL"), "INCOMPATIBLE_BOUND_METRIC"),
        ("missing-never", lambda x: x["edges"][0]["true"].update(nonarrival_token=None), "MISSING_NEVER_OUTCOME"),
        ("right-censored", lambda x: x["edges"][0]["true"].update(censor_semantics="right_censored"), "CENSORING_NOT_COMPOSABLE"),
        ("clock-pair", lambda x: x["edges"][0]["approx"].update(clock_unit="ms"), "TRUE_APPROX_CONTRACT_MISMATCH"),
        ("controller-pair", lambda x: x["edges"][0]["approx"].update(controller_digest="other"), "TRUE_APPROX_CONTRACT_MISMATCH"),
        ("chain-schema", lambda x: change_both(x, "source_schema", "Broken.v9"), "CHAIN_SCHEMA_DISCONTINUITY"),
        ("chain-clock", lambda x: change_both(x, "clock_id", "other-clock"), "CHAIN_CLOCK_DISCONTINUITY"),
        ("nonsimultaneous", lambda x: x["edges"][0]["terms"][0]["confidence"].update(simultaneous=False), "NONSIMULTANEOUS_CONFIDENCE"),
        ("postselection", lambda x: x["edges"][0]["terms"][0]["confidence"].update(selection_aware=False), "POSTSELECTION_UNCOVERED"),
        ("alpha-overrun", lambda x: [e["terms"][0]["confidence"].update(alpha="0.03") for e in x["edges"]], "CONFIDENCE_BUDGET_EXCEEDED"),
        ("negative-radius", lambda x: x["edges"][0]["terms"][1].update(radius="-0.1"), "INVALID_RADIUS"),
        ("stale-pair", lambda x: x["edges"][0]["terms"][1].update(pair_digest="stale"), "CERTIFICATE_PAIR_MISMATCH"),
        ("wrong-source-scope", lambda x: x["edges"][0]["terms"][0]["confidence"].update(family_scope_digest="partial"), "CONFIDENCE_SCOPE_MISMATCH"),
        ("wrong-law-schema", lambda x: x["edges"][0]["approx"].update(law_schema="cif-at-H"), "UNSUPPORTED_LAW_SCHEMA"),
        ("broken-law-chain", lambda x: x["edges"][0]["terms"][1].update(from_law_digest="unrelated"), "CERTIFICATE_CHAIN_DISCONTINUITY"),
        ("wrong-law-endpoint", lambda x: x["edges"][0]["terms"][1].update(to_law_digest="wrong"), "CERTIFICATE_CHAIN_ENDPOINT_MISMATCH"),
        ("event-clock", lambda x: x["event_query"].update(clock_unit="ms"), "EVENT_CONTRACT_MISMATCH"),
        ("event-law", lambda x: x["event_query"].update(computed_from_law_digest="other"), "PREDICTED_LAW_RECEIPT_MISMATCH"),
    ]
    for name, mutate, expected in tests:
        try:
            validate(changed(mutate))
        except ContractError as exc:
            need(exc.code == expected, "WRONG_REJECTION_CODE",
                 f"{name}: expected {expected}, got {exc.code}")
            print(f"PASS reject {name}: {exc.code}")
        else:
            raise AssertionError(f"negative control accepted: {name}")
    print(f"PASS {len(tests)} fail-closed negative controls")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSON file with a typed handoff certificate sequence")
    parser.add_argument("--output", type=Path, help="optional validation-result JSON path")
    args = parser.parse_args()
    if args.input:
        try:
            result = validate(json.loads(args.input.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError, ContractError) as exc:
            rendered = json.dumps({"status": "REJECT", "error": str(exc)}, indent=2)
            print(rendered)
            if args.output:
                args.output.write_text(rendered + "\n", encoding="utf-8")
            raise SystemExit(2) from exc
        rendered = json.dumps(result, indent=2, default=str)
        print(rendered)
        if args.output:
            args.output.write_text(rendered + "\n", encoding="utf-8")
        return
    self_test()


if __name__ == "__main__":
    main()
