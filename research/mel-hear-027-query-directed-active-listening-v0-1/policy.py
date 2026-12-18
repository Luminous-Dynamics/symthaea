#!/usr/bin/env python3
"""Query-directed active auditory analysis policy, MEL-HEAR-027 v0.1.

Consumes the finite claim-identifiability case contract from MEL-HEAR-026.
It selects measurement plans; it neither executes nor authorizes them.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any

INPUT_SCHEMA = "mel-hear-027-policy-input-v0.1"
REPORT_SCHEMA = "mel-hear-027-policy-report-v0.1"
RESOURCES = ("latency_ms", "compute_units", "memory_mib", "energy_mj", "human_minutes")
EPS = 1e-12


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def valid_sha(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _exact_keys(value: object, keys: set[str], where: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{where} must have exactly fields {sorted(keys)}")
    return value


def _finite_nonnegative(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{where} must be a finite non-negative number")
    return float(value)


def load_identifiability_evaluator():
    dependency = Path("research/mel-hear-026-claim-identifiability-v0-1/evaluate.py")
    candidates = []
    override = os.environ.get("MEL_HEAR_026_EVALUATOR")
    if override:
        candidates.append(Path(override).expanduser())
    candidates.extend(parent / dependency for parent in Path(__file__).resolve().parents)
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        searched = ", ".join(str(candidate) for candidate in candidates)
        raise RuntimeError(f"MEL-HEAR-026 evaluator not found; searched: {searched}")
    spec = importlib.util.spec_from_file_location("mel_hear_026_evaluate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load MEL-HEAR-026 evaluator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_IDENTIFIABILITY = load_identifiability_evaluator()


def validate_policy_case(case: dict[str, Any]) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    _exact_keys(case, {
        "case_id", "identifiability_case", "query_id", "history_sha256",
        "prior_by_hypothesis", "decision_loss_matrix", "budget", "selection_mode", "actions",
    }, "policy_case")
    if not isinstance(case["case_id"], str) or not case["case_id"]:
        raise ValueError("invalid policy case_id")
    if not valid_sha(case["history_sha256"]):
        raise ValueError("invalid history_sha256")
    if case["selection_mode"] not in {"robust_worst_case", "calibrated_evsi"}:
        raise ValueError("unsupported selection_mode")
    ident_case = case["identifiability_case"]
    if not isinstance(ident_case, dict):
        raise ValueError("identifiability_case must be an object")
    cert = _IDENTIFIABILITY.compute_certificate(ident_case, case["query_id"])
    admissible = cert["admissible_hypothesis_ids"]
    prior = case["prior_by_hypothesis"]
    if not isinstance(prior, dict):
        raise ValueError("prior_by_hypothesis must be an object")
    if not admissible:
        # No posterior over an empty admissible set is defined.
        if prior:
            raise ValueError("not-estimable case must have an empty prior map")
    elif case["selection_mode"] == "robust_worst_case":
        # Robust mode deliberately needs no probability model, prior, or loss matrix.
        if prior:
            raise ValueError("robust_worst_case mode must not supply a prior distribution")
        if case["decision_loss_matrix"] is not None:
            raise ValueError("robust_worst_case mode must not supply a probabilistic decision loss matrix")
    else:
        if set(prior) != set(admissible):
            raise ValueError("prior_by_hypothesis must exactly match MEL-HEAR-026 admissible hypotheses")
        total = 0.0
        for hid, probability in prior.items():
            p = _finite_nonnegative(probability, f"prior[{hid}]")
            if p <= 0.0:
                raise ValueError(f"prior[{hid}] must be strictly positive for every admissible hypothesis")
            if p > 1.0:
                raise ValueError(f"prior[{hid}] exceeds one")
            total += p
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("prior probabilities must sum to one")
        validate_decision_loss_matrix(case["decision_loss_matrix"], ident_case, case["query_id"], admissible)

    budget = _exact_keys(case["budget"], set(RESOURCES), "budget")
    for key, value in budget.items():
        _finite_nonnegative(value, f"budget.{key}")
    if not isinstance(case["actions"], list):
        raise ValueError("actions must be an array")
    action_ids: set[str] = set()
    for action in case["actions"]:
        validate_action_shape(action, action_ids)
    return cert, admissible, budget


def validate_decision_loss_matrix(matrix: object, ident_case: dict[str, Any], query_id: str, admissible: list[str]) -> None:
    matrix = _exact_keys(matrix, {"rows"}, "decision_loss_matrix")
    by_id = {h["hypothesis_id"]: h for h in ident_case["hypotheses"]}
    truth_values = {canonical_value(by_id[hid]["query_values"][query_id])[0] for hid in admissible}
    rows = matrix["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("decision_loss_matrix.rows must be a non-empty array")
    decision_keys: set[str] = set()
    for row in rows:
        _exact_keys(row, {"decision_value", "losses"}, "decision_loss_matrix row")
        decision_key = canonical_value(row["decision_value"])[0]
        if decision_key in decision_keys:
            raise ValueError("duplicate decision value in loss matrix")
        decision_keys.add(decision_key)
        losses = row["losses"]
        if not isinstance(losses, list):
            raise ValueError("decision loss row losses must be an array")
        observed_truths: set[str] = set()
        for item in losses:
            _exact_keys(item, {"true_value", "loss"}, "decision loss item")
            truth_key = canonical_value(item["true_value"])[0]
            if truth_key not in truth_values or truth_key in observed_truths:
                raise ValueError("loss matrix has unknown or duplicate true_value")
            observed_truths.add(truth_key)
            _finite_nonnegative(item["loss"], "decision loss")
        if observed_truths != truth_values:
            raise ValueError("each decision must specify loss for every currently admissible query value")
    if decision_keys != truth_values:
        raise ValueError("decision values must exactly cover the admissible query-value set")


def validate_action_shape(action: dict[str, Any], seen_ids: set[str]) -> None:
    common = {
        "action_id", "query_id", "history_sha256", "input_audio_sha256",
        "model_class_sha256", "implementation_sha256", "configuration_sha256",
        "support_sha256", "outcome_model_sha256", "rights_status", "costs",
        "mode", "outcomes", "calibration",
    }
    _exact_keys(action, common, "action")
    aid = action["action_id"]
    if not isinstance(aid, str) or not aid or aid in seen_ids:
        raise ValueError("invalid or duplicate action_id")
    seen_ids.add(aid)
    for key in ("history_sha256", "input_audio_sha256", "model_class_sha256", "implementation_sha256", "configuration_sha256", "support_sha256", "outcome_model_sha256"):
        if not valid_sha(action[key]):
            raise ValueError(f"invalid action digest: {aid}/{key}")
    if action["rights_status"] not in {"cleared", "restricted", "unknown"}:
        raise ValueError(f"invalid rights_status: {aid}")
    if action["mode"] not in {"robust", "calibrated"}:
        raise ValueError(f"invalid action mode: {aid}")
    costs = _exact_keys(action["costs"], set(RESOURCES), f"{aid}.costs")
    for key, value in costs.items():
        _finite_nonnegative(value, f"{aid}.costs.{key}")
    if not isinstance(action["outcomes"], list) or not action["outcomes"]:
        raise ValueError(f"{aid}.outcomes must be a non-empty array")
    outcome_ids: set[str] = set()
    if action["mode"] == "robust":
        if action["calibration"] is not None:
            raise ValueError(f"robust action {aid} must not carry probabilistic calibration")
        for outcome in action["outcomes"]:
            _exact_keys(outcome, {"outcome_id", "compatible_hypothesis_ids"}, f"{aid}.outcome")
            oid = outcome["outcome_id"]
            if not isinstance(oid, str) or not oid or oid in outcome_ids:
                raise ValueError(f"invalid or duplicate outcome id for {aid}")
            outcome_ids.add(oid)
            ids = outcome["compatible_hypothesis_ids"]
            if not isinstance(ids, list) or not ids or any(not isinstance(x, str) or not x for x in ids) or len(ids) != len(set(ids)):
                raise ValueError(f"invalid compatible hypothesis IDs for {aid}/{oid}")
    else:
        calibration = _exact_keys(action["calibration"], {
            "status", "calibration_artifact_sha256", "heldout_split_sha256",
            "report_sha256", "conditioning_mode", "conditioning_history_sha256",
        }, f"{aid}.calibration")
        if calibration["status"] not in {"qualified", "unqualified"}:
            raise ValueError(f"invalid calibration status for {aid}")
        for key in ("calibration_artifact_sha256", "heldout_split_sha256", "report_sha256", "conditioning_history_sha256"):
            if not valid_sha(calibration[key]):
                raise ValueError(f"invalid calibration digest: {aid}/{key}")
        if calibration["conditioning_mode"] not in {"history_conditional", "marginal"}:
            raise ValueError(f"invalid conditioning_mode for {aid}")
        for outcome in action["outcomes"]:
            _exact_keys(outcome, {"outcome_id", "likelihood_by_hypothesis"}, f"{aid}.outcome")
            oid = outcome["outcome_id"]
            if not isinstance(oid, str) or not oid or oid in outcome_ids:
                raise ValueError(f"invalid or duplicate outcome id for {aid}")
            outcome_ids.add(oid)
            if not isinstance(outcome["likelihood_by_hypothesis"], dict):
                raise ValueError(f"invalid likelihood map for {aid}/{oid}")
            for hid, likelihood in outcome["likelihood_by_hypothesis"].items():
                value = _finite_nonnegative(likelihood, f"{aid}/{oid}/{hid}")
                if value > 1.0:
                    raise ValueError(f"likelihood exceeds one: {aid}/{oid}/{hid}")
    expected_model_digest = digest({
        "history_sha256": action["history_sha256"],
        "outcomes": action["outcomes"],
        "calibration": action["calibration"],
    })
    if action["outcome_model_sha256"] != expected_model_digest:
        raise ValueError(f"outcome model digest does not bind exact outcomes/calibration/history: {aid}")


def _query_values(ident_case: dict[str, Any], query_id: str, ids: list[str]) -> list[Any]:
    by_id = {h["hypothesis_id"]: h for h in ident_case["hypotheses"]}
    values = {canonical_value(by_id[hid]["query_values"][query_id]) for hid in ids}
    return [value for _, value in sorted(values, key=lambda item: item[0])]


def canonical_value(value: Any) -> tuple[str, Any]:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return encoded, value


def ambiguity_pairs(values: list[Any]) -> int:
    count = len({canonical_value(v)[0] for v in values})
    return count * (count - 1) // 2


def _entropy(probabilities: list[float]) -> float:
    return -sum(p * math.log2(p) for p in probabilities if p > 0.0)


def _decision_risk(prior: dict[str, float], query_values: dict[str, Any], loss_matrix: dict[str, Any]) -> float:
    expected_losses = []
    for row in loss_matrix["rows"]:
        loss_by_truth = {canonical_value(item["true_value"])[0]: float(item["loss"]) for item in row["losses"]}
        risk = sum(probability * loss_by_truth[canonical_value(query_values[hid])[0]] for hid, probability in prior.items())
        expected_losses.append(risk)
    return min(expected_losses, default=math.inf)


def _cost_score(costs: dict[str, float], budget: dict[str, float]) -> float:
    score = 0.0
    for key in RESOURCES:
        limit = budget[key]
        cost = costs[key]
        if limit == 0.0:
            if cost > 0.0:
                return math.inf
        else:
            score += cost / limit
    return score


def _common_rejection_reasons(action: dict[str, Any], case: dict[str, Any], ident_case: dict[str, Any], budget: dict[str, float]) -> list[str]:
    reasons: list[str] = []
    if action["query_id"] != case["query_id"]:
        reasons.append("query_mismatch")
    if action["history_sha256"] != case["history_sha256"]:
        reasons.append("history_mismatch")
    if action["input_audio_sha256"] != ident_case["observation"]["audio_sha256"] or action["model_class_sha256"] != ident_case["model_class"]["model_class_sha256"]:
        reasons.append("evidence_or_model_class_mismatch")
    if action["rights_status"] != "cleared":
        reasons.append("rights_not_cleared")
    if any(action["costs"][key] > budget[key] for key in RESOURCES):
        reasons.append("over_budget")
    return reasons


def _evaluate_action(action: dict[str, Any], policy_case: dict[str, Any], ident_case: dict[str, Any], admissible: list[str], budget: dict[str, float], baseline_pairs: int) -> dict[str, Any]:
    reasons = _common_rejection_reasons(action, policy_case, ident_case, budget)
    if action["mode"] != ("robust" if policy_case["selection_mode"] == "robust_worst_case" else "calibrated"):
        reasons.append("wrong_action_mode")
    if action["mode"] == "calibrated":
        calibration = action["calibration"]
        if calibration["status"] != "qualified":
            reasons.append("calibration_unqualified")
        if calibration["conditioning_mode"] != "history_conditional" or calibration["conditioning_history_sha256"] != policy_case["history_sha256"]:
            reasons.append("outcome_model_not_conditioned_on_exact_history")
    if reasons:
        return {"action_id": action["action_id"], "eligible": False, "rejection_reasons": sorted(set(reasons)), "mode": action["mode"]}

    values_by_id = {h["hypothesis_id"]: h["query_values"][policy_case["query_id"]] for h in ident_case["hypotheses"] if h["hypothesis_id"] in admissible}
    outcomes: list[dict[str, Any]] = []
    if action["mode"] == "robust":
        union: set[str] = set()
        residuals: list[int] = []
        for outcome in action["outcomes"]:
            ids = outcome["compatible_hypothesis_ids"]
            if any(hid not in set(admissible) for hid in ids):
                raise ValueError(f"robust outcome {action['action_id']}/{outcome['outcome_id']} refers outside current admissible set")
            union.update(ids)
            vals = _query_values(ident_case, policy_case["query_id"], ids)
            pairs = ambiguity_pairs(vals)
            residuals.append(pairs)
            outcomes.append({"outcome_id": outcome["outcome_id"], "compatible_hypothesis_ids": sorted(ids), "identified_values": vals, "ambiguity_pairs": pairs})
        if union != set(admissible):
            raise ValueError(f"robust action {action['action_id']} does not cover every admissible hypothesis")
        worst = max(residuals, default=baseline_pairs)
        return {
            "action_id": action["action_id"], "eligible": True, "rejection_reasons": [], "mode": "robust",
            "outcomes": outcomes, "worst_case_residual_ambiguity_pairs": worst,
            "worst_case_ambiguity_reduction": baseline_pairs - worst,
            "expected_residual_ambiguity_pairs": None, "decision_evsi": None,
            "latent_entropy_reduction_bits": None, "resolution_probability": None,
            "normalized_resource_cost": _cost_score(action["costs"], budget),
        }

    # Calibrated likelihoods are explicitly conditional on the exact ordered history.
    prior = policy_case["prior_by_hypothesis"]
    likelihoods_by_h = {hid: {} for hid in admissible}
    for outcome in action["outcomes"]:
        likelihood_map = outcome["likelihood_by_hypothesis"]
        if set(likelihood_map) != set(admissible):
            raise ValueError(f"calibrated action {action['action_id']} outcome must cover exactly current admissible hypotheses")
        for hid, likelihood in likelihood_map.items():
            likelihoods_by_h[hid][outcome["outcome_id"]] = float(likelihood)
    for hid, rows in likelihoods_by_h.items():
        if not math.isclose(sum(rows.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"calibrated action {action['action_id']} likelihoods for {hid} do not sum to one")

    outcome_probability: dict[str, float] = {}
    outcome_rows: dict[str, dict[str, float]] = {}
    expected_ambiguity = 0.0
    expected_posterior_risk = 0.0
    expected_posterior_entropy = 0.0
    resolution_probability = 0.0
    for outcome in action["outcomes"]:
        oid = outcome["outcome_id"]
        probs = {hid: likelihoods_by_h[hid][oid] for hid in admissible}
        py = sum(prior[hid] * probs[hid] for hid in admissible)
        outcome_probability[oid] = py
        # A zero-prior hypothesis has zero posterior support even when the
        # likelihood model assigns this outcome non-zero likelihood.
        support = [hid for hid in admissible if prior[hid] * probs[hid] > 0.0]
        vals = _query_values(ident_case, policy_case["query_id"], support)
        pairs = ambiguity_pairs(vals)
        outcome_rows[oid] = {"probability": py, "support": support, "values": vals, "ambiguity_pairs": pairs}
        if py <= 0.0:
            continue
        posterior = {hid: prior[hid] * probs[hid] / py for hid in admissible}
        expected_ambiguity += py * pairs
        expected_posterior_risk += py * _decision_risk(posterior, values_by_id, policy_case["decision_loss_matrix"])
        expected_posterior_entropy += py * _entropy(list(posterior.values()))
        if ident_case["model_class"]["exhaustive"] and len(vals) == 1:
            resolution_probability += py
        outcomes.append({
            "outcome_id": oid, "probability": py, "compatible_hypothesis_ids": support,
            "identified_values": vals, "ambiguity_pairs": pairs,
            "posterior_decision_risk": _decision_risk(posterior, values_by_id, policy_case["decision_loss_matrix"]),
        })
    if not math.isclose(sum(outcome_probability.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"calibrated action {action['action_id']} outcome probabilities do not sum to one")
    current_risk = _decision_risk(prior, values_by_id, policy_case["decision_loss_matrix"])
    prior_entropy = _entropy(list(prior.values()))
    return {
        "action_id": action["action_id"], "eligible": True, "rejection_reasons": [], "mode": "calibrated",
        "outcomes": outcomes, "worst_case_residual_ambiguity_pairs": max((r["ambiguity_pairs"] for r in outcome_rows.values()), default=baseline_pairs),
        "worst_case_ambiguity_reduction": baseline_pairs - max((r["ambiguity_pairs"] for r in outcome_rows.values()), default=baseline_pairs),
        "expected_residual_ambiguity_pairs": expected_ambiguity,
        "expected_ambiguity_reduction": baseline_pairs - expected_ambiguity,
        "current_bayes_decision_risk": current_risk,
        "expected_posterior_bayes_decision_risk": expected_posterior_risk,
        "decision_evsi": current_risk - expected_posterior_risk,
        "prior_latent_entropy_bits": prior_entropy,
        "expected_posterior_latent_entropy_bits": expected_posterior_entropy,
        "latent_entropy_reduction_bits": prior_entropy - expected_posterior_entropy,
        "resolution_probability": resolution_probability,
        "normalized_resource_cost": _cost_score(action["costs"], budget),
    }


def evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    cert, admissible, budget = validate_policy_case(case)
    values = cert["identified_values"]
    baseline_pairs = ambiguity_pairs(values)
    exhaustive = case["identifiability_case"]["model_class"]["exhaustive"]
    disposition = cert["disposition"]
    result_base = {
        "case_id": case["case_id"], "query_id": case["query_id"],
        "baseline_disposition": disposition, "baseline_identified_values": values,
        "baseline_ambiguity_pairs": baseline_pairs,
        "model_class_exhaustive": exhaustive,
        "history_sha256": case["history_sha256"],
    }
    if disposition == "not_estimable":
        return {**result_base, "policy_status": "not_estimable", "selected_action_id": None, "reason": "no compatible hypotheses", "candidates": [], "generic_entropy_action_id": None}
    if disposition == "identified_within_declared_class":
        return {**result_base, "policy_status": "already_identified", "selected_action_id": None, "reason": "query is already identified within the declared exhaustive model class", "candidates": [], "generic_entropy_action_id": None}
    if len(values) == 1 and not exhaustive:
        return {**result_base, "policy_status": "unresolved", "selected_action_id": None, "reason": "singleton in an incomplete candidate set cannot certify global identification", "candidates": [], "generic_entropy_action_id": None}

    candidates = [
        _evaluate_action(a, case, case["identifiability_case"], admissible, budget, baseline_pairs)
        for a in case["actions"]
    ]
    eligible = [c for c in candidates if c["eligible"]]
    generic_entropy_action_id = None
    if case["selection_mode"] == "calibrated_evsi":
        entropy_eligible = [c for c in eligible if c["latent_entropy_reduction_bits"] is not None]
        if entropy_eligible:
            generic_entropy_action_id = sorted(
                entropy_eligible,
                key=lambda c: (-c["latent_entropy_reduction_bits"], c["normalized_resource_cost"], c["action_id"]),
            )[0]["action_id"]
        useful = [c for c in eligible if c["decision_evsi"] is not None and c["decision_evsi"] > EPS]
        if not useful:
            return {**result_base, "policy_status": "no_action", "selected_action_id": None, "reason": "no admissible action has positive query-specific expected decision value", "candidates": candidates, "generic_entropy_action_id": generic_entropy_action_id}
        chosen = sorted(useful, key=lambda c: (-c["decision_evsi"], c["expected_residual_ambiguity_pairs"], c["normalized_resource_cost"], c["action_id"]))[0]
        return {**result_base, "policy_status": "selected", "selected_action_id": chosen["action_id"], "reason": "maximizes expected query-specific decision value among calibrated, history-conditional, rights-cleared, in-budget actions", "candidates": candidates, "generic_entropy_action_id": generic_entropy_action_id}

    robust_eligible = [c for c in eligible if c["mode"] == "robust"]
    improving = [c for c in robust_eligible if c["worst_case_ambiguity_reduction"] > 0]
    if not improving:
        return {**result_base, "policy_status": "no_action", "selected_action_id": None, "reason": "no admissible action guarantees a reduction in query-specific identified-set ambiguity", "candidates": candidates, "generic_entropy_action_id": None}
    chosen = sorted(improving, key=lambda c: (c["worst_case_residual_ambiguity_pairs"], c["normalized_resource_cost"], c["action_id"]))[0]
    return {**result_base, "policy_status": "selected", "selected_action_id": chosen["action_id"], "reason": "minimizes worst-case query-specific ambiguity; no probability model was assumed", "candidates": candidates, "generic_entropy_action_id": None}


def evaluate_input(payload: dict[str, Any]) -> dict[str, Any]:
    _exact_keys(payload, {"schema_version", "policy_id", "cases"}, "input")
    if payload["schema_version"] != INPUT_SCHEMA:
        raise ValueError("unsupported policy input schema")
    if not isinstance(payload["policy_id"], str) or not payload["policy_id"]:
        raise ValueError("invalid policy_id")
    if not isinstance(payload["cases"], list) or not payload["cases"]:
        raise ValueError("cases must be non-empty")
    seen: set[str] = set()
    results = []
    for case in payload["cases"]:
        if not isinstance(case, dict) or not isinstance(case.get("case_id"), str) or not case["case_id"]:
            raise ValueError("each policy case must be an object with a non-empty case_id")
        if case["case_id"] in seen:
            raise ValueError("duplicate case_id")
        seen.add(case["case_id"])
        results.append(evaluate_case(case))
    selected = sum(r["policy_status"] == "selected" for r in results)
    already = sum(r["policy_status"] == "already_identified" for r in results)
    no_action = sum(r["policy_status"] == "no_action" for r in results)
    unresolved = sum(r["policy_status"] == "unresolved" for r in results)
    return {
        "schema_version": REPORT_SCHEMA,
        "policy_id": payload["policy_id"],
        "case_count": len(results),
        "selected_count": selected,
        "already_identified_count": already,
        "no_action_count": no_action,
        "unresolved_count": unresolved,
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    report = evaluate_input(payload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"cases={report['case_count']}")
    print(f"selected={report['selected_count']}")
    print(f"already_identified={report['already_identified_count']}")
    print(f"no_action={report['no_action_count']}")
    print(f"unresolved={report['unresolved_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
