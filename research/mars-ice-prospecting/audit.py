"""Synthetic-only contract checks; not Mars geology, reserve estimation or actuation."""
from math import isfinite

BUDGET_KEYS = ("sols", "robot_hours", "energy_kwh", "sample_mass_kg")
POLICIES = {"fixed_grid", "posterior_mean", "maximum_uncertainty", "expected_information_gain", "decision_value", "seeded_random"}
STAGES = ("remote_indication", "in_situ_characterization", "spatial_continuity", "accessible_feedstock", "extraction_demonstrated", "qualified_product", "delivered_service")
REQUIREMENTS = {
    "remote_indication": {"orbital_remote_observation"},
    "in_situ_characterization": {"calibrated_in_situ_sample"},
    "spatial_continuity": {"spatial_model_validation"},
    "accessible_feedstock": {"access_test"},
    "extraction_demonstrated": {"extraction_test", "mass_energy_balance"},
    "qualified_product": {"independent_product_assay", "product_specification"},
    "delivered_service": {"consumer_delivery_measurement", "consumer_acceptance"},
}
INDEPENDENT = {"calibrated_in_situ_sample", "spatial_model_validation", "access_test", "extraction_test", "mass_energy_balance", "independent_product_assay", "consumer_delivery_measurement", "consumer_acceptance"}
CALIBRATED = {"calibrated_in_situ_sample", "independent_product_assay", "consumer_delivery_measurement"}
FORBIDDEN = {"hidden_evaluator", "ground_truth", "oracle_label", "truth_label", "actual_resource", "evaluator_truth"}


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and isfinite(x)


def _leaks(value):
    if isinstance(value, dict):
        return any(str(k).lower() in FORBIDDEN or _leaks(v) for k, v in value.items())
    if isinstance(value, list):
        return any(_leaks(v) for v in value)
    return False


def audit_campaign(packet):
    """Return deterministic issue codes; [] means structural conformance."""
    issues = []
    if packet.get("evidence_class") != "synthetic_fixture":
        issues.append("EVIDENCE_CLASS_NOT_SYNTHETIC")
    budget = packet.get("campaign_budget")
    valid_budget = isinstance(budget, dict) and all(k in budget and _number(budget[k]) and budget[k] >= 0 for k in BUDGET_KEYS)
    if not valid_budget:
        issues.append("CAMPAIGN_BUDGET_INVALID")
        budget = {}
    arms = packet.get("policy_arms")
    if not isinstance(arms, list):
        issues.append("POLICY_ARMS_MISSING")
        arms = []
    deployable, seen = set(), set()
    for arm in arms:
        if not isinstance(arm, dict) or not isinstance(arm.get("policy_id"), str):
            issues.append("POLICY_ARM_INVALID")
            continue
        pid = arm["policy_id"]
        if pid in seen:
            issues.append("POLICY_ID_DUPLICATE")
        seen.add(pid)
        if arm.get("deployable") is True:
            deployable.add(pid)
            if arm.get("budget") != budget:
                issues.append("POLICY_BUDGET_MISMATCH:" + pid)
            if arm.get("observation_access") != "policy_view":
                issues.append("DEPLOYABLE_POLICY_ACCESS_INVALID:" + pid)
        elif pid == "perfect_information_oracle" and arm.get("observation_access") != "hidden_evaluator":
            issues.append("ORACLE_ACCESS_NOT_EXPLICIT")
    missing = POLICIES - deployable
    if missing:
        issues.append("DEPLOYABLE_BASELINE_MISSING:" + ",".join(sorted(missing)))
    view = packet.get("policy_view")
    if not isinstance(view, dict):
        issues.append("POLICY_VIEW_MISSING")
    elif _leaks(view):
        issues.append("HIDDEN_TRUTH_LEAK")
    hidden = packet.get("hidden_evaluator")
    if not isinstance(hidden, dict) or hidden.get("not_for_policy") is not True:
        issues.append("HIDDEN_EVALUATOR_BOUNDARY_MISSING")
    actions = packet.get("candidate_actions")
    if not isinstance(actions, list) or not actions:
        issues.append("CANDIDATE_ACTIONS_MISSING")
        actions = []
    action_ids = set()
    for action in actions:
        if not isinstance(action, dict):
            issues.append("ACTION_INVALID")
            continue
        aid = action.get("action_id")
        if not isinstance(aid, str) or not aid:
            issues.append("ACTION_ID_MISSING")
            aid = "<missing>"
        elif aid in action_ids:
            issues.append("ACTION_ID_DUPLICATE:" + aid)
        action_ids.add(aid)
        cost = action.get("cost")
        if not isinstance(cost, dict) or not all(k in cost and _number(cost[k]) and cost[k] >= 0 for k in BUDGET_KEYS):
            issues.append("ACTION_COST_INVALID:" + aid)
        elif valid_budget and any(cost[k] > budget[k] for k in BUDGET_KEYS):
            issues.append("ACTION_EXCEEDS_CAMPAIGN_BUDGET:" + aid)
        if action.get("enabled") is True and action.get("preserve_status") != "clear":
            issues.append("ACTION_NOT_PRESERVE_CLEARED:" + aid)
        depth = action.get("depth_interval_m")
        if not isinstance(depth, list) or len(depth) != 2 or not all(_number(x) for x in depth) or depth[0] < 0 or depth[1] <= depth[0]:
            issues.append("ACTION_DEPTH_INTERVAL_INVALID:" + aid)
    sources = packet.get("source_register")
    if not isinstance(sources, list) or not sources:
        issues.append("SOURCE_REGISTER_MISSING")
    else:
        source_ids = [s.get("source_id") for s in sources if isinstance(s, dict)]
        if len(source_ids) != len(sources) or any(not isinstance(x, str) or not x for x in source_ids):
            issues.append("SOURCE_REGISTER_ENTRY_INVALID")
        elif len(set(source_ids)) != len(source_ids):
            issues.append("SOURCE_ID_DUPLICATE")
    return sorted(set(issues))


def assess_claim(claim):
    """PASS/FAIL/DEFER evidence-stage check; PASS is synthetic-contract-only."""
    stage = claim.get("claimed_stage")
    if stage not in STAGES:
        return {"status": "DEFER", "reasons": ["UNKNOWN_CLAIM_STAGE"]}
    evidence = claim.get("evidence")
    if not isinstance(evidence, list):
        return {"status": "DEFER", "reasons": ["EVIDENCE_LIST_MISSING"]}
    ids = [e.get("evidence_id") for e in evidence if isinstance(e, dict)]
    if len(ids) != len(evidence) or any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        return {"status": "DEFER", "reasons": ["EVIDENCE_ID_MISSING_OR_DUPLICATE"]}
    required = set().union(*(REQUIREMENTS[s] for s in STAGES[:STAGES.index(stage) + 1]))
    by_kind = {}
    for item in evidence:
        by_kind.setdefault(item.get("kind"), []).append(item)
    missing = sorted(k for k in required if k not in by_kind)
    if missing:
        return {"status": "DEFER", "reasons": ["REQUIRED_EVIDENCE_MISSING:" + ",".join(missing)]}
    scope, depth = claim.get("scope_id"), claim.get("depth_interval_m")
    if not isinstance(scope, str) or not scope or not isinstance(depth, list) or len(depth) != 2:
        return {"status": "DEFER", "reasons": ["CLAIM_SCOPE_MISSING"]}
    for kind in sorted(required):
        for item in by_kind[kind]:
            eid = item["evidence_id"]
            if item.get("scope_id") != scope or item.get("depth_interval_m") != depth:
                return {"status": "DEFER", "reasons": ["EVIDENCE_SCOPE_OR_DEPTH_MISMATCH:" + eid]}
            if item.get("result") == "contradict":
                return {"status": "FAIL", "reasons": ["CONTRADICTORY_EVIDENCE:" + eid]}
            if item.get("result") != "support":
                return {"status": "DEFER", "reasons": ["INCONCLUSIVE_EVIDENCE:" + eid]}
            if item.get("origin") not in {"physical_observation", "synthetic_fixture"}:
                return {"status": "DEFER", "reasons": ["NON_OBSERVATIONAL_EVIDENCE:" + eid]}
            if kind in INDEPENDENT and item.get("independent") is not True:
                return {"status": "DEFER", "reasons": ["INDEPENDENCE_NOT_ESTABLISHED:" + eid]}
            if kind in CALIBRATED and not item.get("calibration_ref"):
                return {"status": "DEFER", "reasons": ["CALIBRATION_REFERENCE_MISSING:" + eid]}
            if not item.get("measurement_ref"):
                return {"status": "DEFER", "reasons": ["MEASUREMENT_REFERENCE_MISSING:" + eid]}
    return {"status": "PASS", "supported_stage": stage, "reasons": ["SYNTHETIC_CONTRACT_CONFORMANCE_ONLY"]}
