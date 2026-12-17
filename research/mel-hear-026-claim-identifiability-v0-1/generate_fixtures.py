#!/usr/bin/env python3
"""Generate deterministic finite-class identifiability fixtures and gold run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from evaluate import compute_certificate, CASE_SCHEMA, RUN_SCHEMA, canonical

ROOT = Path(__file__).resolve().parent


def sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def hypothesis(hid: str, predicted_audio: str, residual: float, parameterization: str, values: dict) -> dict:
    return {
        "hypothesis_id": hid,
        "predicted_observation_sha256": sha(predicted_audio),
        "normalized_forward_residual": residual,
        "parameterization_sha256": sha(parameterization),
        "query_values": values,
    }


def case(case_id: str, model_id: str, exhaustive: bool, scope: str, threshold: float, queries: list[dict], hypotheses: list[dict]) -> dict:
    return {
        "schema_version": CASE_SCHEMA,
        "case_id": case_id,
        "observation": {"audio_sha256": sha("observed-audio:" + case_id), "sample_clock_sha256": sha("clock:16000:mono:" + case_id)},
        "model_class": {
            "model_class_id": model_id,
            "model_class_sha256": sha("model-class:" + model_id),
            "exhaustive": exhaustive,
            "scope": scope,
            "completeness_attestation_sha256": sha("enumeration-attestation:" + model_id) if exhaustive else None,
            "compatibility": {"metric": "normalized_forward_residual_l2", "threshold": threshold},
        },
        "queries": queries,
        "hypotheses": hypotheses,
    }


def generate() -> tuple[dict, dict, dict]:
    q = lambda query_id, prop, scope, typ="boolean": {
        "query_id": query_id, "property": prop, "target_scope": scope, "value_type": typ
    }
    cases = [
        case(
            "MEL026-001-SAME-PITCH-UNISON", "two-source-unison-v1", True,
            "finite_synthetic_exact_model_class", 0.01,
            [
                q("pitch_440_present", "pitch_event_present", "mixture"),
                q("source_a_generates_440", "source_contributes_pitch", "source:A"),
                q("source_count", "source_count", "mixture", "integer"),
            ],
            [
                hypothesis("h-source-a-sings", "render:unison", 0.0, "source-a-active", {"pitch_440_present": True, "source_a_generates_440": True, "source_count": 2}),
                hypothesis("h-source-b-sings", "render:unison", 0.0, "source-b-active", {"pitch_440_present": True, "source_a_generates_440": False, "source_count": 2}),
            ],
        ),
        case(
            "MEL026-002-INCOMPLETE-CANDIDATE-SET", "curated-candidate-set-v1", False,
            "incomplete_candidate_set_only", 0.02,
            [q("pitch_440_present", "pitch_event_present", "mixture")],
            [hypothesis("h-observed-candidate", "render:incomplete", 0.0, "candidate-1", {"pitch_440_present": True})],
        ),
        case(
            "MEL026-003-RESIDUAL-THRESHOLD", "finite-with-nuisance-v1", True,
            "finite_synthetic_exact_model_class", 0.05,
            [
                q("source_a_active", "source_activity", "source:A"),
                q("mixture_has_event", "pitch_event_present", "mixture"),
            ],
            [
                hypothesis("h-best-fit", "render:threshold", 0.01, "best-fit", {"source_a_active": True, "mixture_has_event": True}),
                hypothesis("h-rejected", "render:threshold-alt", 0.08, "high-residual-alt", {"source_a_active": False, "mixture_has_event": False}),
            ],
        ),
        case(
            "MEL026-004-NO-COMPATIBLE-HYPOTHESIS", "misspecified-model-v1", True,
            "finite_synthetic_exact_model_class", 0.001,
            [q("source_a_active", "source_activity", "source:A")],
            [hypothesis("h-bad-fit-a", "render:bad-a", 0.1, "bad-a", {"source_a_active": True}),
             hypothesis("h-bad-fit-b", "render:bad-b", 0.2, "bad-b", {"source_a_active": False})],
        ),
        case(
            "MEL026-005-HARMONIC-AMBIGUITY", "harmonic-ambiguous-v1", True,
            "finite_synthetic_exact_model_class", 0.02,
            [
                q("perceptual_pitch_220", "perceived_pitch", "mixture", "integer"),
                q("physical_fundamental_220", "physical_fundamental_frequency_hz", "mixture", "integer"),
            ],
            [
                hypothesis("h-220-fundamental", "render:harmonic", 0.0, "220-fundamental", {"perceptual_pitch_220": 220, "physical_fundamental_220": 220}),
                hypothesis("h-110-with-second-harmonic", "render:harmonic-alt", 0.001, "110-fundamental", {"perceptual_pitch_220": 220, "physical_fundamental_220": 110}),
            ],
        ),
        case(
            "MEL026-006-STEREO-DIVERSITY", "stereo-diversity-v1", True,
            "finite_synthetic_exact_model_class", 0.01,
            [
                q("source_a_left", "source_spatial_position", "source:A", "string"),
                q("pitch_440_present", "pitch_event_present", "mixture"),
            ],
            [
                hypothesis("h-left-separation", "render:stereo", 0.0, "source-a-left", {"source_a_left": "left", "pitch_440_present": True}),
                hypothesis("h-right-separation", "render:stereo-alt", 0.2, "source-a-right", {"source_a_left": "right", "pitch_440_present": True}),
            ],
        ),
    ]
    case_set = {"schema_version": "mel-hear-026-case-set-v0.1", "cases": cases}
    certificates = [compute_certificate(c, q["query_id"]) for c in cases for q in c["queries"]]
    run = {
        "schema_version": RUN_SCHEMA,
        "system_id_sha256": sha("mel-hear-026-reference-enumerator-v0.1"),
        "configuration_sha256": sha("canonical-enumerator-config-v0.1"),
        "certificates": certificates,
    }
    return case_set, run, {"schema_version": "mel-hear-026-reference-certificates-v0.1", "certificates": certificates}


def write_fixtures(outdir: Path) -> dict:
    case_set, run, expected = generate()
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "case-set-v0.1.json").write_bytes(canonical(case_set) + b"\n")
    (outdir / "reference-run-v0.1.json").write_bytes(canonical(run) + b"\n")
    (outdir / "reference-certificates-v0.1.json").write_bytes(canonical(expected) + b"\n")
    return {"cases": len(case_set["cases"]), "queries": len(run["certificates"]), "fixtures": "written"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "fixtures")
    args = parser.parse_args()
    print(json.dumps(write_fixtures(args.out), sort_keys=True))


if __name__ == "__main__":
    main()
