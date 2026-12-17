#!/usr/bin/env python3
"""SMGF candidate-hypothesis oracle with target-rival contrast and background rejection.

Research-only synthetic reference. Scores are uncalibrated evidence margins,
not probabilities or proof of physical causation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def validate_case(case: dict[str, Any]) -> None:
    candidates = case.get("candidates")
    evidence = case.get("evidence")
    if not isinstance(candidates, list) or len(candidates) < 3:
        raise ValueError(f"{case.get('id')}: candidates must contain at least two events and background")
    ids = []
    backgrounds = 0
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("candidate must be an object")
        cid = candidate.get("id")
        kind = candidate.get("kind")
        prior = candidate.get("prior", 0.0)
        if not isinstance(cid, str) or not cid or cid in ids:
            raise ValueError(f"{case.get('id')}: candidate ids must be unique non-empty strings")
        if kind not in ("event", "background"):
            raise ValueError(f"{case.get('id')}: invalid candidate kind {kind}")
        if kind == "background":
            backgrounds += 1
        if not isinstance(prior, (int, float)) or isinstance(prior, bool):
            raise ValueError("candidate prior must be numeric")
        ids.append(cid)
    if backgrounds != 1:
        raise ValueError(f"{case.get('id')}: exactly one background candidate is required")
    if not isinstance(evidence, list):
        raise ValueError(f"{case.get('id')}: evidence must be an array")
    id_set = set(ids)
    for item in evidence:
        if not isinstance(item, dict):
            raise ValueError("evidence item must be an object")
        dep = item.get("dependence_id")
        quality = item.get("quality")
        supports = item.get("supports")
        if not isinstance(dep, str) or not dep:
            raise ValueError("dependence_id must be a non-empty string")
        if not isinstance(quality, (int, float)) or isinstance(quality, bool) or not 0.0 <= quality <= 1.0:
            raise ValueError("quality must be between 0 and 1")
        if not isinstance(item.get("eligible"), bool):
            raise ValueError("eligible must be boolean")
        if not isinstance(supports, dict) or not set(supports).issubset(id_set):
            raise ValueError("supports must be a mapping to known candidate ids")
        for score in supports.values():
            if not isinstance(score, (int, float)) or isinstance(score, bool) or not -1.0 <= score <= 1.0:
                raise ValueError("support values must be in [-1, 1]")
    if not isinstance(case.get("min_margin", 0.1), (int, float)) or case.get("min_margin", 0.1) < 0:
        raise ValueError("min_margin must be a non-negative number")


def score_case(case: dict[str, Any], *, use_lineage: bool = True) -> dict[str, Any]:
    """Aggregate evidence by acquisition-dependence group, then rank hypotheses.

    Derived views in one dependence group contribute one mean score per
    candidate. Distinct dependence groups contribute separately. When lineage
    is disabled, each record is treated as independent (the negative control).
    """
    validate_case(case)
    candidates = {c["id"]: c for c in case["candidates"]}
    scores = {cid: float(c.get("prior", 0.0)) for cid, c in candidates.items()}
    eligible = [e for e in case["evidence"] if e["eligible"] and e["quality"] > 0]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for idx, item in enumerate(eligible):
        group = item["dependence_id"] if use_lineage else f"{item['dependence_id']}#{idx}"
        grouped.setdefault(group, []).append(item)

    root_contributions: dict[str, dict[str, float]] = {}
    for group, items in grouped.items():
        contribution = {}
        for cid in candidates:
            # One acquisition group contributes its mean quality-weighted view,
            # independent of how many crops/transcripts/captions it generated.
            contribution[cid] = sum(float(x["quality"]) * float(x["supports"].get(cid, 0.0)) for x in items) / len(items)
            scores[cid] += contribution[cid]
        root_contributions[group] = contribution

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    top_id, top_score = ranked[0]
    runner_up_id, runner_up_score = ranked[1]
    margin = top_score - runner_up_score
    min_margin = float(case.get("min_margin", 0.1))
    if not eligible:
        decision = "abstain"
        reason = "no_eligible_evidence"
    elif margin <= min_margin:
        decision = "abstain"
        reason = "insufficient_candidate_margin"
    elif candidates[top_id]["kind"] == "background":
        decision = "background"
        reason = "background_candidate_wins"
    else:
        decision = top_id
        reason = "event_candidate_wins"

    event_ids = [cid for cid, c in candidates.items() if c["kind"] == "event"]
    best_event = max(event_ids, key=lambda cid: (scores[cid], cid))
    background_id = next(cid for cid, c in candidates.items() if c["kind"] == "background")
    contrast_target = case.get("contrast_target", best_event)
    contrast_rival = case.get("contrast_rival")
    if contrast_target not in event_ids:
        raise ValueError("contrast_target must identify an event candidate")
    if contrast_rival is None:
        rival_ids = [cid for cid in event_ids if cid != contrast_target]
        contrast_rival = max(rival_ids + [background_id], key=lambda cid: (scores[cid], cid))
    if contrast_rival not in candidates or contrast_rival == contrast_target:
        raise ValueError("contrast_rival must identify a distinct candidate")
    target_rival_tau = scores[contrast_target] - scores[contrast_rival]

    return {
        "decision": decision,
        "decision_reason": reason,
        "winner": top_id,
        "winner_score": top_score,
        "runner_up": runner_up_id,
        "runner_up_score": runner_up_score,
        "decision_margin": margin,
        "best_event": best_event,
        "contrast_target": contrast_target,
        "contrast_rival": contrast_rival,
        "target_rival_tau": target_rival_tau,
        "candidate_scores": scores,
        "eligible_observation_count": len(eligible),
        "independent_group_count": len(grouped),
        "root_contributions": root_contributions,
        "score_kind": "uncalibrated_evidence_margin",
    }


def swap_target_rival_roles(case: dict[str, Any], target_id: str, rival_id: str) -> dict[str, Any]:
    """Return a copy with target/rival evidence slots swapped in every record."""
    if target_id == rival_id:
        raise ValueError("target and rival must differ")
    copied = json.loads(json.dumps(case))
    ids = {c["id"] for c in copied["candidates"]}
    if target_id not in ids or rival_id not in ids:
        raise ValueError("target/rival must be candidate ids")
    for item in copied["evidence"]:
        supports = item["supports"]
        target_score = supports.get(target_id, 0.0)
        rival_score = supports.get(rival_id, 0.0)
        supports[target_id] = rival_score
        supports[rival_id] = target_score
    return copied


def evaluate(data: dict[str, Any]) -> dict[str, Any]:
    if data.get("schema_version") != 1 or not isinstance(data.get("cases"), list):
        raise ValueError("unsupported fixture schema")
    ids: set[str] = set()
    rows = []
    correct = false_foreground = background_cases = abstentions = 0
    for case in data["cases"]:
        cid = case.get("id")
        if not isinstance(cid, str) or not cid or cid in ids:
            raise ValueError("fixture case ids must be unique non-empty strings")
        ids.add(cid)
        truth = case.get("truth")
        if truth not in {"event_a", "event_b", "background", "abstain"}:
            raise ValueError(f"{cid}: unsupported synthetic truth label")
        result = score_case(case)
        ok = result["decision"] == truth
        correct += ok
        background_cases += truth == "background"
        false_foreground += truth == "background" and result["decision"] not in ("background", "abstain")
        abstentions += result["decision"] == "abstain"
        rows.append({"id": cid, "truth": truth, "prediction": result["decision"], "correct": ok, "margin": result["decision_margin"], "tau": result["target_rival_tau"], "independent_groups": result["independent_group_count"], "observations": result["eligible_observation_count"]})
    n = len(rows)
    return {
        "suite_id": data.get("suite_id"),
        "case_count": n,
        "decision_accuracy": correct / n if n else 0.0,
        "false_foreground_rate_on_background": false_foreground / background_cases if background_cases else None,
        "background_case_count": background_cases,
        "abstention_rate": abstentions / n if n else 0.0,
        "cases": rows,
        "interpretation": "Synthetic candidate-ranking smoke test. Margins are uncalibrated and do not establish physical causality.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("cases_v0_1.json"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    raw = args.cases.read_bytes()
    data = json.loads(raw)
    report = evaluate(data)
    report["case_file_sha256"] = hashlib.sha256(raw).hexdigest()
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
