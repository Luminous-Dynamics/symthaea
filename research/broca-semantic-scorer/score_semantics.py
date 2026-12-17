#!/usr/bin/env python3
"""Deterministic scorer for normalized single-proposition Broca outputs.

Scores a canonical representation, not natural-language text. It does not
parse model output, infer evidence, or establish real-world semantic accuracy.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
VALID_POLARITY = {"positive", "negative", "unknown"}
VALID_MODALITY = {"actual", "possible", "necessary", "permitted", "prohibited", "desired", "counterfactual", "unknown"}
VALID_EPISTEMIC = {"asserted", "observed", "reported", "inferred", "hypothetical", "unknown"}
VALID_TEMPORAL = {"before", "after", "during", "overlap", "contains", "starts", "finishes", "unknown"}


def _norm_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip().casefold()


def validate_frame(frame: Any, label: str) -> dict[str, Any]:
    if not isinstance(frame, dict):
        raise ValueError(f"{label} must be an object")
    required = {"predicate", "arguments", "polarity", "modality", "epistemic", "temporal", "causal_relation", "evidence_refs"}
    missing = required - set(frame)
    if missing:
        raise ValueError(f"{label} missing required keys: {sorted(missing)}")
    predicate = _norm_text(frame["predicate"], f"{label}.predicate")
    args = frame["arguments"]
    if not isinstance(args, dict) or not args:
        raise ValueError(f"{label}.arguments must be a non-empty object")
    normalized_args = {}
    for role, entity in args.items():
        normalized_args[_norm_text(role, f"{label}.argument role").upper()] = _norm_text(entity, f"{label}.argument entity")
    polarity = _norm_text(frame["polarity"], f"{label}.polarity")
    modality = _norm_text(frame["modality"], f"{label}.modality")
    epistemic = _norm_text(frame["epistemic"], f"{label}.epistemic")
    if polarity not in VALID_POLARITY:
        raise ValueError(f"{label}.polarity invalid: {polarity}")
    if modality not in VALID_MODALITY:
        raise ValueError(f"{label}.modality invalid: {modality}")
    if epistemic not in VALID_EPISTEMIC:
        raise ValueError(f"{label}.epistemic invalid: {epistemic}")
    temporal = frame["temporal"]
    if not isinstance(temporal, dict) or set(temporal) != {"relation", "interval_ref"}:
        raise ValueError(f"{label}.temporal must contain relation and interval_ref")
    temporal_relation = _norm_text(temporal["relation"], f"{label}.temporal.relation")
    if temporal_relation not in VALID_TEMPORAL:
        raise ValueError(f"{label}.temporal.relation invalid: {temporal_relation}")
    temporal_ref = _norm_text(temporal["interval_ref"], f"{label}.temporal.interval_ref")
    causal = frame["causal_relation"]
    if causal is not None:
        if not isinstance(causal, dict) or set(causal) != {"relation", "target_event"}:
            raise ValueError(f"{label}.causal_relation must be null or contain relation and target_event")
        causal = {
            "relation": _norm_text(causal["relation"], f"{label}.causal_relation.relation"),
            "target_event": _norm_text(causal["target_event"], f"{label}.causal_relation.target_event"),
        }
    evidence = frame["evidence_refs"]
    if not isinstance(evidence, list):
        raise ValueError(f"{label}.evidence_refs must be an array")
    normalized_evidence = sorted({_norm_text(x, f"{label}.evidence_ref") for x in evidence})
    return {
        "predicate": predicate, "arguments": normalized_args,
        "polarity": polarity, "modality": modality, "epistemic": epistemic,
        "temporal": {"relation": temporal_relation, "interval_ref": temporal_ref},
        "causal_relation": causal, "evidence_refs": normalized_evidence,
    }


def _atoms(frame: dict[str, Any], include_provenance: bool = False) -> Counter[tuple[str, str]]:
    atoms: Counter[tuple[str, str]] = Counter()
    atoms[("predicate", frame["predicate"])] += 1
    for role, entity in frame["arguments"].items():
        atoms[("arguments", f"{role}={entity}")] += 1
    for field in ("polarity", "modality", "epistemic"):
        atoms[(field, frame[field])] += 1
    atoms[("temporal", f"{frame['temporal']['relation']}@{frame['temporal']['interval_ref']}")] += 1
    causal = frame["causal_relation"]
    if causal is not None:
        atoms[("causal_relation", f"{causal['relation']}->{causal['target_event']}")] += 1
    if include_provenance:
        for ref in frame["evidence_refs"]:
            atoms[("evidence_refs", ref)] += 1
    return atoms


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def score_dataset(data: dict[str, Any]) -> dict[str, Any]:
    if data.get("schema_version") != SCHEMA_VERSION or not isinstance(data.get("cases"), list):
        raise ValueError("unsupported fixture schema")
    ids: set[str] = set()
    semantic_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    provenance_counts = [0, 0, 0]
    exact = role_direction_cases = role_direction_correct = 0
    per_case = []
    for index, case in enumerate(data["cases"]):
        case_id = _norm_text(case.get("id"), f"cases[{index}].id")
        if case_id in ids:
            raise ValueError(f"duplicate case id: {case_id}")
        ids.add(case_id)
        gold = validate_frame(case.get("gold"), f"{case_id}.gold")
        pred = validate_frame(case.get("prediction"), f"{case_id}.prediction")
        gold_sem, pred_sem = _atoms(gold), _atoms(pred)
        tp_atoms, fp_atoms, fn_atoms = gold_sem & pred_sem, pred_sem - gold_sem, gold_sem - pred_sem
        is_exact = gold_sem == pred_sem
        exact += is_exact
        for field in {k for k, _ in gold_sem} | {k for k, _ in pred_sem}:
            g = Counter({a:n for a,n in gold_sem.items() if a[0] == field})
            p = Counter({a:n for a,n in pred_sem.items() if a[0] == field})
            c = semantic_counts[field]
            c[0] += sum((g & p).values())
            c[1] += sum((p - g).values())
            c[2] += sum((g - p).values())
        gp = Counter({a:n for a,n in _atoms(gold, True).items() if a[0] == "evidence_refs"})
        pp = Counter({a:n for a,n in _atoms(pred, True).items() if a[0] == "evidence_refs"})
        provenance_counts[0] += sum((gp & pp).values())
        provenance_counts[1] += sum((pp - gp).values())
        provenance_counts[2] += sum((gp - pp).values())
        if "critical_role_direction" in case.get("tags", []):
            role_direction_cases += 1
            role_direction_correct += gold["arguments"] == pred["arguments"]
        per_case.append({
            "id": case_id, "tags": case.get("tags", []),
            "exact_semantic_match": is_exact,
            "false_asserted_slots": sum(fp_atoms.values()),
            "missed_gold_slots": sum(fn_atoms.values()),
        })
    n = len(per_case)
    fields = {field: _prf(*counts) for field, counts in sorted(semantic_counts.items())}
    tp, fp, fn = (sum(c[i] for c in semantic_counts.values()) for i in range(3))
    return {
        "schema_version": 1, "suite_id": data.get("suite_id"), "case_count": n,
        "exact_semantic_match_rate": exact / n if n else 0.0,
        "semantic_slot_micro": _prf(tp, fp, fn),
        "semantic_slot_by_field": fields,
        "critical_role_direction": {
            "correct": role_direction_correct, "total": role_direction_cases,
            "accuracy": role_direction_correct / role_direction_cases if role_direction_cases else None,
        },
        "provenance_ref_match": _prf(*provenance_counts),
        "per_case": per_case,
        "interpretation": "Synthetic scorer fixtures only. False asserted slots are mismatches against this gold frame, not an independent real-world entailment judgment.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("cases_v0_1.json"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    raw = args.cases.read_bytes()
    report = score_dataset(json.loads(raw))
    report["case_file_sha256"] = hashlib.sha256(raw).hexdigest()
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
