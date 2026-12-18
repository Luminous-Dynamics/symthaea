#!/usr/bin/env python3
"""Generate deterministic, rights-free MEL-HEAR-027 policy fixtures."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from policy import INPUT_SCHEMA, digest

RESOURCES = ("latency_ms", "compute_units", "memory_mib", "energy_mj", "human_minutes")
QUERY_ID = "pitch_present"


def sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def base_identifiability(case_id: str, *, values: dict[str, bool] | None = None, exhaustive: bool = True, residual: float = 0.0) -> dict[str, Any]:
    hypotheses = []
    for i in range(1, 9):
        hid = f"h{i}"
        default_value = i <= 4
        hypotheses.append({
            "hypothesis_id": hid,
            "predicted_observation_sha256": sha(f"{case_id}/predicted/{hid}"),
            "normalized_forward_residual": residual,
            "parameterization_sha256": sha(f"{case_id}/parameters/{hid}"),
            "query_values": {QUERY_ID: (values or {}).get(hid, default_value)},
        })
    return {
        "schema_version": "mel-hear-026-identifiability-case-v0.1",
        "case_id": f"{case_id}-ident",
        "observation": {
            "audio_sha256": sha(f"{case_id}/audio"),
            "sample_clock_sha256": sha(f"{case_id}/clock"),
        },
        "model_class": {
            "model_class_id": f"{case_id}-finite-acoustic-model",
            "model_class_sha256": sha(f"{case_id}/model-class"),
            "exhaustive": exhaustive,
            "scope": "synthetic finite fixture; eight admitted source/explanation hypotheses",
            "completeness_attestation_sha256": sha(f"{case_id}/completeness") if exhaustive else None,
            "compatibility": {"metric": "normalized_forward_residual_l2", "threshold": 0.1},
        },
        "queries": [{
            "query_id": QUERY_ID,
            "property": "presence of a 440 Hz pitch event in the mixture",
            "target_scope": "mixture-level event presence; not source attribution",
            "value_type": "boolean",
        }],
        "hypotheses": hypotheses,
    }


def costs(*, latency: float, compute: float, memory: float, energy: float, human: float = 0.0) -> dict[str, float]:
    return dict(zip(RESOURCES, (latency, compute, memory, energy, human), strict=True))


def make_action(
    *, action_id: str, ident: dict[str, Any], history: str, mode: str,
    outcomes: list[dict[str, Any]], action_costs: dict[str, float],
    rights: str = "cleared", calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if mode == "calibrated" and calibration is None:
        calibration = globals()["calibration"](history, action_id)
    action = {
        "action_id": action_id,
        "query_id": QUERY_ID,
        "history_sha256": history,
        "input_audio_sha256": ident["observation"]["audio_sha256"],
        "model_class_sha256": ident["model_class"]["model_class_sha256"],
        "implementation_sha256": sha(f"{action_id}/implementation-v1"),
        "configuration_sha256": sha(f"{action_id}/configuration-v1"),
        "support_sha256": sha(f"{action_id}/support-v1"),
        "outcome_model_sha256": "0" * 64,
        "rights_status": rights,
        "costs": action_costs,
        "mode": mode,
        "outcomes": outcomes,
        "calibration": calibration,
    }
    action["outcome_model_sha256"] = digest({
        "history_sha256": history,
        "outcomes": outcomes,
        "calibration": calibration,
    })
    return action


def binary_loss_matrix() -> dict[str, Any]:
    return {"rows": [
        {"decision_value": True, "losses": [{"true_value": True, "loss": 0.0}, {"true_value": False, "loss": 1.0}]},
        {"decision_value": False, "losses": [{"true_value": True, "loss": 1.0}, {"true_value": False, "loss": 0.0}]},
    ]}


def partition_outcomes() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source = []
    for i in range(4):
        source.append({"outcome_id": f"source-class-{i+1}", "compatible_hypothesis_ids": [f"h{i+1}", f"h{i+5}"]})
    pitch = [
        {"outcome_id": "pitch-present", "compatible_hypothesis_ids": ["h1", "h2", "h3", "h4"]},
        {"outcome_id": "pitch-absent", "compatible_hypothesis_ids": ["h5", "h6", "h7", "h8"]},
    ]
    return source, pitch


def calibrated_outcomes(source: list[dict[str, Any]], pitch: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    def convert(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted = []
        for item in items:
            support = set(item["compatible_hypothesis_ids"])
            converted.append({
                "outcome_id": item["outcome_id"],
                "likelihood_by_hypothesis": {f"h{i}": (1.0 if f"h{i}" in support else 0.0) for i in range(1, 9)},
            })
        return converted
    return convert(source), convert(pitch)


def calibration(history: str, action_id: str) -> dict[str, Any]:
    return {
        "status": "qualified",
        "calibration_artifact_sha256": sha(f"{action_id}/calibration-artifact"),
        "heldout_split_sha256": sha(f"{action_id}/heldout-split"),
        "report_sha256": sha(f"{action_id}/calibration-report"),
        "conditioning_mode": "history_conditional",
        "conditioning_history_sha256": history,
    }


def make_payload() -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    source_robust, pitch_robust = partition_outcomes()

    # Source entropy prefers source disambiguation; the user query is pitch presence.
    case_id = "query-misalignment"
    ident = base_identifiability(case_id)
    history = sha(f"{case_id}/history")
    source_cal, pitch_cal = calibrated_outcomes(source_robust, pitch_robust)
    source_action_id, pitch_action_id = "separator-source-classification", "direct-pitch-probe"
    actions = [
        make_action(action_id=source_action_id, ident=ident, history=history, mode="calibrated", outcomes=source_cal,
                    action_costs=costs(latency=120, compute=20, memory=64, energy=8)),
        make_action(action_id=pitch_action_id, ident=ident, history=history, mode="calibrated", outcomes=pitch_cal,
                    action_costs=costs(latency=30, compute=2, memory=8, energy=1)),
    ]
    cases.append({
        "case_id": case_id, "identifiability_case": ident, "query_id": QUERY_ID,
        "history_sha256": history, "prior_by_hypothesis": {f"h{i}": 0.125 for i in range(1, 9)},
        "decision_loss_matrix": binary_loss_matrix(),
        "budget": costs(latency=500, compute=100, memory=256, energy=100, human=5),
        "selection_mode": "calibrated_evsi", "actions": actions,
    })

    # Robust variant: no prior or likelihood model is supplied or assumed.
    case_id = "robust-query-misalignment"
    ident = base_identifiability(case_id)
    history = sha(f"{case_id}/history")
    cases.append({
        "case_id": case_id, "identifiability_case": ident, "query_id": QUERY_ID,
        "history_sha256": history, "prior_by_hypothesis": {}, "decision_loss_matrix": None,
        "budget": costs(latency=500, compute=100, memory=256, energy=100, human=5),
        "selection_mode": "robust_worst_case",
        "actions": [
            make_action(action_id="robust-source-separation", ident=ident, history=history, mode="robust", outcomes=source_robust,
                        action_costs=costs(latency=120, compute=20, memory=64, energy=8)),
            make_action(action_id="robust-direct-pitch-probe", ident=ident, history=history, mode="robust", outcomes=pitch_robust,
                        action_costs=costs(latency=30, compute=2, memory=8, energy=1)),
        ],
    })

    # The queried property is invariant across every admitted explanation.
    case_id = "already-identified"
    ident = base_identifiability(case_id, values={f"h{i}": True for i in range(1, 9)})
    history = sha(f"{case_id}/history")
    cases.append({
        "case_id": case_id, "identifiability_case": ident, "query_id": QUERY_ID,
        "history_sha256": history, "prior_by_hypothesis": {}, "decision_loss_matrix": None,
        "budget": costs(latency=500, compute=100, memory=256, energy=100, human=5),
        "selection_mode": "robust_worst_case", "actions": [],
    })

    # One value in an incomplete candidate set cannot certify global identification.
    case_id = "incomplete-candidate-singleton"
    ident = base_identifiability(case_id, values={f"h{i}": True for i in range(1, 9)}, exhaustive=False)
    history = sha(f"{case_id}/history")
    cases.append({
        "case_id": case_id, "identifiability_case": ident, "query_id": QUERY_ID,
        "history_sha256": history, "prior_by_hypothesis": {}, "decision_loss_matrix": None,
        "budget": costs(latency=500, compute=100, memory=256, energy=100, human=5),
        "selection_mode": "robust_worst_case", "actions": [],
    })

    # Rights and budget prevent both candidate measurements from being selected.
    case_id = "no-feasible-action"
    ident = base_identifiability(case_id)
    history = sha(f"{case_id}/history")
    source_cal, pitch_cal = calibrated_outcomes(source_robust, pitch_robust)
    cases.append({
        "case_id": case_id, "identifiability_case": ident, "query_id": QUERY_ID,
        "history_sha256": history, "prior_by_hypothesis": {f"h{i}": 0.125 for i in range(1, 9)},
        "decision_loss_matrix": binary_loss_matrix(),
        "budget": costs(latency=10, compute=1, memory=4, energy=0.5, human=0),
        "selection_mode": "calibrated_evsi",
        "actions": [
            make_action(action_id="over-budget-pitch-probe", ident=ident, history=history, mode="calibrated", outcomes=pitch_cal,
                        action_costs=costs(latency=30, compute=2, memory=8, energy=1)),
            make_action(action_id="rights-unknown-separation", ident=ident, history=history, mode="calibrated", outcomes=source_cal,
                        action_costs=costs(latency=5, compute=0.5, memory=2, energy=0.2), rights="unknown"),
        ],
    })

    # A calibration bound to different history cannot be used.
    case_id = "history-mismatch"
    ident = base_identifiability(case_id)
    history = sha(f"{case_id}/history")
    _, pitch_cal = calibrated_outcomes(source_robust, pitch_robust)
    bad_cal = calibration(sha("other-history"), "bad-history-action")
    bad_action = make_action(action_id="marginalized-pitch-probe", ident=ident, history=history, mode="calibrated", outcomes=pitch_cal,
                             action_costs=costs(latency=30, compute=2, memory=8, energy=1), calibration=bad_cal)
    cases.append({
        "case_id": case_id, "identifiability_case": ident, "query_id": QUERY_ID,
        "history_sha256": history, "prior_by_hypothesis": {f"h{i}": 0.125 for i in range(1, 9)},
        "decision_loss_matrix": binary_loss_matrix(),
        "budget": costs(latency=500, compute=100, memory=256, energy=100, human=5),
        "selection_mode": "calibrated_evsi", "actions": [bad_action],
    })

    # Zero compatible hypotheses must not create a fake posterior.
    case_id = "not-estimable"
    ident = base_identifiability(case_id, residual=1.0)
    history = sha(f"{case_id}/history")
    cases.append({
        "case_id": case_id, "identifiability_case": ident, "query_id": QUERY_ID,
        "history_sha256": history, "prior_by_hypothesis": {}, "decision_loss_matrix": None,
        "budget": costs(latency=500, compute=100, memory=256, energy=100, human=5),
        "selection_mode": "robust_worst_case", "actions": [],
    })

    return {"schema_version": INPUT_SCHEMA, "policy_id": "query-directed-identifiability-policy-v0.1", "cases": cases}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = make_payload()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "policy-input-v0.1.json").write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"cases={len(payload['cases'])}")
    print("query_misalignment_expected=separator-source-classification:2.0_bits;direct-pitch-probe:1.0_bit;direct-pitch-probe:selected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
