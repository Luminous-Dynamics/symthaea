#!/usr/bin/env python3
"""Strict normalizer for one explicit relation in a Broca text extraction response.

This is not a natural-language parser or a semantic truth oracle. It accepts a
structured FACT/ENTITY/RELATION/ROLE response and refuses underspecified,
ambiguous, or multi-relation inputs. The emitted sidecar is hash-bound to the
exact generated text supplied by the caller.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

PARSER_NAME = "symthaea-strict-llm-frame-normalizer"
PARSER_VERSION = "0.1.0"
ENTITY_TYPES = {
    "person", "organization", "org", "place", "location", "event",
    "concept", "quantity", "number", "temporal", "time", "date",
    "artifact", "object", "thing", "process", "property",
}
ROLES = {
    "agent", "patient", "instrument", "context", "goal", "source",
    "destination", "temporal", "time", "location", "place", "cause",
    "result", "effect",
}
ROLE_CANONICAL = {
    "agent": "AGENT", "patient": "PATIENT", "instrument": "INSTRUMENT",
    "context": "CONTEXT", "goal": "GOAL", "source": "SOURCE",
    "destination": "DESTINATION", "temporal": "TEMPORAL", "time": "TEMPORAL",
    "location": "LOCATION", "place": "LOCATION", "cause": "CAUSE",
    "result": "RESULT", "effect": "RESULT",
}
YES_NO = {"yes", "no"}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _confidence(value: str, field: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be an explicit numeric confidence") from exc
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise ValueError(f"{field} must be finite and in [0, 1]")
    return parsed


def parse_response(response: str) -> dict[str, Any]:
    """Parse exactly one complete FACT containing exactly one RELATION."""
    if not isinstance(response, str) or not response.strip():
        raise ValueError("extraction_response must be a non-empty string")

    facts: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line_number, raw in enumerate(response.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("FACT:") or line == "FACT":
            if current is not None:
                facts.append(current)
            if line not in {"FACT:", "FACT"}:
                raise ValueError(f"line {line_number}: FACT header must not contain inline data")
            current = {"entities": [], "entity_metadata": [], "relations": [], "roles": {}}
            continue
        if current is None:
            raise ValueError(f"line {line_number}: content before first FACT header")
        if line.startswith("ENTITY:"):
            parts = [part.strip() for part in line[len("ENTITY:"):].split("|")]
            if len(parts) != 3 or not all(parts):
                raise ValueError(f"line {line_number}: ENTITY requires name | type | confidence")
            name, entity_type, confidence = parts
            if entity_type.casefold() not in ENTITY_TYPES:
                raise ValueError(f"line {line_number}: unsupported or unknown entity type {entity_type!r}")
            entity_confidence = _confidence(confidence, f"line {line_number} ENTITY confidence")
            current["entities"].append(name)
            current["entity_metadata"].append({
                "name": name,
                "type": entity_type,
                "confidence_uncalibrated": entity_confidence,
            })
        elif line.startswith("RELATION:"):
            parts = [part.strip() for part in line[len("RELATION:"):].split("|")]
            if len(parts) != 6 or not all(parts):
                raise ValueError(
                    f"line {line_number}: RELATION requires subject | predicate | object | causal | negated | confidence"
                )
            subject, predicate, obj, causal, negated, confidence = parts
            if causal.casefold() not in YES_NO or negated.casefold() not in YES_NO:
                raise ValueError(f"line {line_number}: causal and negated must each be explicit yes/no")
            relation_confidence = _confidence(confidence, f"line {line_number} RELATION confidence")
            current["relations"].append({
                "subject": subject, "predicate": predicate, "object": obj,
                "causal": causal.casefold() == "yes",
                "negated": negated.casefold() == "yes",
                "confidence_uncalibrated": relation_confidence,
            })
        elif line.startswith("ROLE:"):
            assignment = line[len("ROLE:"):].strip()
            if assignment.count("=") != 1:
                raise ValueError(f"line {line_number}: ROLE requires exactly one '='")
            name, role = (part.strip() for part in assignment.split("=", 1))
            if not name or not role or role.casefold() not in ROLES:
                raise ValueError(f"line {line_number}: invalid or unknown ROLE assignment")
            if name in current["roles"]:
                raise ValueError(f"line {line_number}: duplicate ROLE assignment for {name!r}")
            current["roles"][name] = ROLE_CANONICAL[role.casefold()]
        else:
            raise ValueError(f"line {line_number}: unsupported response line; refusing to ignore it")

    if current is not None:
        facts.append(current)
    if len(facts) != 1:
        raise ValueError(f"expected exactly one FACT block; received {len(facts)}")

    fact = facts[0]
    if len(fact["relations"]) != 1:
        raise ValueError(f"expected exactly one RELATION; received {len(fact['relations'])}")
    relation = fact["relations"][0]
    if relation["subject"] == relation["object"]:
        raise ValueError("self-relations are outside this v0.1 normalizer scope")
    entity_set = set(fact["entities"])
    if len(entity_set) != len(fact["entities"]):
        raise ValueError("duplicate ENTITY declarations are ambiguous")
    role_entities = set(fact["roles"])
    if role_entities != entity_set:
        missing = sorted(entity_set - role_entities)
        unknown = sorted(role_entities - entity_set)
        raise ValueError(f"ROLE assignments must cover exactly the declared entities; missing={missing}, unknown={unknown}")
    for endpoint in (relation["subject"], relation["object"]):
        if endpoint not in entity_set:
            raise ValueError(f"relation endpoint {endpoint!r} lacks an explicit ENTITY declaration")
    role_values = list(fact["roles"].values())
    if len(set(role_values)) != len(role_values):
        raise ValueError("semantic role collision; v0.1 cannot represent multiple fillers for one role")
    subject_role = fact["roles"][relation["subject"]]
    object_role = fact["roles"][relation["object"]]
    if relation["causal"] and (subject_role, object_role) != ("CAUSE", "RESULT"):
        raise ValueError("causal=yes requires explicit subject=Cause and object=Result roles")

    # Preserve all explicitly role-labelled participants, not only the two
    # relation endpoints. Reject collisions rather than dropping adjuncts.
    arguments = {role: entity for entity, role in fact["roles"].items()}
    causal_relation = None
    if relation["causal"]:
        causal_relation = {
            "relation": relation["predicate"],
            "target_event": relation["object"],
        }
    frame = {
        "predicate": relation["predicate"],
        "arguments": arguments,
        "polarity": "negative" if relation["negated"] else "positive",
        # The source extraction format has no modality, epistemic, or temporal
        # fields. Keep them unknown rather than deriving them from prose.
        "modality": "unknown",
        "epistemic": "unknown",
        "temporal": {"relation": "unknown", "interval_ref": "unknown"},
        "causal_relation": causal_relation,
        "evidence_refs": [],
    }
    return {
        "semantic_frame": frame,
        "relation_confidence_uncalibrated": relation["confidence_uncalibrated"],
        "entity_count": len(fact["entities"]),
        "entity_metadata": fact["entity_metadata"],
    }


def normalize_record(record: dict[str, Any]) -> dict[str, Any]:
    case_id = record.get("case_id")
    source_text = record.get("source_text")
    response = record.get("extraction_response")
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("case_id must be a non-empty string")
    if not isinstance(source_text, str) or not source_text.strip():
        raise ValueError(f"{case_id}: source_text must be a non-empty exact generated string")
    parsed = parse_response(response)
    digest = sha256_text(source_text)
    # The content hash is a provenance locator, not proof that the extracted
    # proposition is entailed by the text.
    parsed["semantic_frame"]["evidence_refs"] = [f"sha256:{digest}"]
    return {
        "case_id": case_id,
        "source_text_sha256": digest,
        "parser": {
            "name": PARSER_NAME,
            "version": PARSER_VERSION,
            "confidence_semantics": "uncalibrated extraction score; not probability",
            "scope": "exactly-one-relation structured LLM response; not a natural-language parser",
            "entity_metadata": parsed["entity_metadata"],
            "relation_confidence_uncalibrated": parsed["relation_confidence_uncalibrated"],
        },
        "semantic_frame": parsed["semantic_frame"],
        "normalizer_metadata": {
            "entity_count": parsed["entity_count"],
        },
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{path}:{line_number}: each JSONL row must be an object")
        case_id = item.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"{path}:{line_number}: case_id must be a non-empty string")
        if case_id in seen:
            raise ValueError(f"{path}:{line_number}: duplicate case_id {case_id!r}")
        seen.add(case_id)
        records.append(item)
    if not records:
        raise ValueError(f"{path}: no input records")
    return records


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True, help="JSONL with case_id, source_text, extraction_response")
    cli.add_argument("--out", type=Path, required=True, help="proposition sidecar JSONL for adapt_broca_report.py")
    args = cli.parse_args()
    output = [normalize_record(row) for row in load_jsonl(args.input)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in output), encoding="utf-8")
    print(json.dumps({"status": "normalized", "case_count": len(output), "parser": PARSER_NAME, "version": PARSER_VERSION}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
