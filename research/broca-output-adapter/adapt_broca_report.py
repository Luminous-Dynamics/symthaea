#!/usr/bin/env python3
"""Fail-closed adapter from broca-decoder-ab JSON + explicit proposition sidecar.

The current StructuredDecoder emits NSM prime role/filler molecules, not a
world-grounded proposition. This adapter therefore never maps those primes to
real entities or predicates. A separately qualified parser must provide a
normalized semantic_frame tied to the exact generated text hash.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

REQUIRED_FRAME_KEYS = {
    "predicate", "arguments", "polarity", "modality", "epistemic",
    "temporal", "causal_relation", "evidence_refs",
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_jsonl(path: Path, id_key: str) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{path}:{line_number}: each JSONL record must be an object")
        case_id = item.get(id_key)
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"{path}:{line_number}: {id_key} must be a non-empty string")
        if case_id in records:
            raise ValueError(f"{path}:{line_number}: duplicate {id_key}: {case_id}")
        records[case_id] = item
    return records


def generated_text(case: dict[str, Any], decoder: str) -> tuple[str, dict[str, Any]]:
    if decoder == "structured":
        structured = case.get("structured")
        if not isinstance(structured, dict):
            raise ValueError(f"{case.get('case_id')}: missing structured decoder output")
        translation = structured.get("translation")
        if not isinstance(translation, dict):
            raise ValueError(f"{case.get('case_id')}: missing structured translation")
        text = translation.get("text")
        readout = structured.get("readout") or {}
        metadata = {
            "decoder": "structured",
            "translator": translation.get("translator"),
            "translation_evidence_level": translation.get("evidence_level"),
            "readout_decoder": readout.get("decoder"),
            "readout_intent": readout.get("intent"),
            "readout_surface": readout.get("surface"),
            "readout_roles": readout.get("roles", []),
            "readout_confidence_uncalibrated": readout.get("confidence"),
        }
    elif decoder == "direct":
        direct = case.get("direct")
        if not isinstance(direct, dict):
            raise ValueError(f"{case.get('case_id')}: missing direct decoder output")
        text = direct.get("text")
        metadata = {
            "decoder": "direct",
            "generation_evidence_level": direct.get("evidence_level"),
            "token_count": direct.get("num_tokens"),
            "generation_hallucination_flag": direct.get("hallucination_flag"),
            "generation_coherence_uncalibrated": direct.get("final_coherence"),
        }
    else:
        raise ValueError(f"unsupported decoder: {decoder}")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{case.get('case_id')}: generated text is empty or missing")
    return text, metadata


def build_dataset(
    report: dict[str, Any],
    gold_records: dict[str, dict[str, Any]],
    proposition_records: dict[str, dict[str, Any]],
    decoder: str = "structured",
) -> dict[str, Any]:
    if not isinstance(report, dict):
        raise ValueError("Broca report must be an object")
    report_cases = report.get("cases")
    if not isinstance(report_cases, list) or not report_cases:
        raise ValueError("Broca report must contain a non-empty cases array")
    indexed: dict[str, dict[str, Any]] = {}
    for item in report_cases:
        if not isinstance(item, dict):
            raise ValueError("each report case must be an object")
        case_id = item.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("each report case must have a non-empty case_id")
        if case_id in indexed:
            raise ValueError(f"duplicate case_id in Broca report: {case_id}")
        indexed[case_id] = item

    expected = set(indexed)
    if set(gold_records) != expected:
        raise ValueError(
            f"gold case IDs must exactly match Broca report; missing={sorted(expected-set(gold_records))}, "
            f"extra={sorted(set(gold_records)-expected)}"
        )
    if set(proposition_records) != expected:
        raise ValueError(
            f"proposition case IDs must exactly match Broca report; missing={sorted(expected-set(proposition_records))}, "
            f"extra={sorted(set(proposition_records)-expected)}"
        )

    for label, records in (("gold", gold_records), ("proposition", proposition_records)):
        for case_id, record in records.items():
            if not isinstance(record, dict):
                raise ValueError(f"{label} record {case_id!r} must be an object")

    gold_has_split = ["split" in gold_records[case_id] for case_id in expected]
    if any(gold_has_split) and not all(gold_has_split):
        raise ValueError("gold split must be supplied for every case or none")
    valid_splits = {"train", "dev", "validation", "val", "test"}

    output_cases = []
    for case_id, broca_case in indexed.items():
        text, metadata = generated_text(broca_case, decoder)
        parsed = proposition_records[case_id]
        expected_hash = sha256_text(text)
        actual_hash = parsed.get("source_text_sha256")
        if actual_hash != expected_hash:
            raise ValueError(
                f"{case_id}: proposition sidecar source_text_sha256 does not match exact generated text"
            )
        parser = parsed.get("parser")
        if not isinstance(parser, dict) or not all(
            isinstance(parser.get(key), str) and parser[key].strip()
            for key in ("name", "version")
        ):
            raise ValueError(f"{case_id}: parser.name and parser.version are required")
        frame = parsed.get("semantic_frame")
        if not isinstance(frame, dict) or not REQUIRED_FRAME_KEYS.issubset(frame):
            missing = sorted(REQUIRED_FRAME_KEYS - set(frame or {}))
            raise ValueError(f"{case_id}: semantic_frame missing required keys: {missing}")
        gold_item = gold_records[case_id]
        gold_frame = gold_item.get("gold_frame")
        if not isinstance(gold_frame, dict):
            raise ValueError(f"{case_id}: gold_frame must be an object")
        source_group_id = gold_item.get("source_group_id")
        if not isinstance(source_group_id, str) or not source_group_id.strip():
            raise ValueError(f"{case_id}: gold source_group_id is required for split hygiene")
        output_case = {
            "id": case_id,
            "source_group_id": source_group_id,
            "tags": gold_item.get("tags", []),
            "gold": gold_frame,
            "prediction": frame,
            "broca_metadata": metadata,
            "proposition_parser": parser,
            "source_text_sha256": expected_hash,
            "source_text": text,
        }
        if "split" in gold_item:
            split = gold_item["split"]
            if not isinstance(split, str) or not split.strip() or split.strip().casefold() not in valid_splits:
                raise ValueError(f"{case_id}: gold split must be one of {sorted(valid_splits)}")
            output_case["split"] = split.strip().casefold()
        output_cases.append(output_case)

    return {
        "schema_version": 1,
        "suite_id": report.get("suite_id", "BROCA-ADAPTED-OUTPUTS"),
        "adapter_version": "broca-output-adapter-v0.1",
        "decoder": decoder,
        "case_count": len(output_cases),
        "cases": output_cases,
        "non_claim": "StructuredDecoder NSM role/filler primes are preserved as metadata and are not treated as named real-world entities or event propositions.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="broca-decoder-ab JSON report")
    parser.add_argument("--gold", type=Path, required=True, help="JSONL: case_id, source_group_id, optional split, gold_frame")
    parser.add_argument("--propositions", type=Path, required=True, help="JSONL: case_id, source_text_sha256, parser, semantic_frame")
    parser.add_argument("--decoder", choices=("structured", "direct"), default="structured")
    parser.add_argument("--out", type=Path, required=True, help="output compatible with score_semantics.py")
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    gold = load_jsonl(args.gold, "case_id")
    propositions = load_jsonl(args.propositions, "case_id")
    adapted = build_dataset(report, gold, propositions, args.decoder)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(adapted, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "adapted", "case_count": adapted["case_count"], "decoder": args.decoder, "out": str(args.out)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
