#!/usr/bin/env python3
"""Generate a deterministic, rights-free synthetic source-to-claim corpus.

The emitted estimated stems are controlled failure-injection proxies, not
outputs from a neural separator and not evidence about a real separator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import wave
from pathlib import Path
from typing import Iterable

SCHEMA = "mel-hear-025-transfer-manifest-v0.1"
SAMPLE_RATE = 16_000
DURATION_SAMPLES = 16_000


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def add_tone(buffer: list[float], frequency: float, start: int, end: int,
             amplitude: float, phase: float = 0.0) -> None:
    start = max(0, start)
    end = min(len(buffer), end)
    if end <= start:
        raise ValueError("invalid synthetic note interval")
    attack = max(1, min(160, (end - start) // 8))
    release = max(1, min(240, (end - start) // 6))
    for i in range(start, end):
        local = i - start
        remaining = end - i
        envelope = min(1.0, local / attack, remaining / release)
        buffer[i] += amplitude * max(0.0, envelope) * math.sin(
            2.0 * math.pi * frequency * i / SAMPLE_RATE + phase
        )


def pcm16(samples: Iterable[float]) -> bytes:
    out = bytearray()
    for sample in samples:
        clipped = max(-0.999969, min(0.999969, float(sample)))
        out.extend(struct.pack("<h", round(clipped * 32767.0)))
    return bytes(out)


def write_wav(path: Path, samples: list[float]) -> str:
    raw = pcm16(samples)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(raw)
    return sha256(path.read_bytes())


def silence() -> list[float]:
    return [0.0] * DURATION_SAMPLES


def make_case(case_id: str, kind: str, outdir: Path) -> dict:
    target = silence()
    distractor = silence()
    target_intervals: list[list[int]] = []
    query_hz = 440.0

    if kind == "present_distinct_sources":
        target_intervals = [[3200, 9600]]
        add_tone(target, query_hz, *target_intervals[0], 0.42)
        add_tone(distractor, 660.0, 3200, 9600, 0.25)
        # Controlled leakage: the estimate retains the target and admits a
        # lower-level distractor component. The output is a stress proxy only.
        estimated = [t + 0.30 * d for t, d in zip(target, distractor)]
        mixture_truth = "present"
        estimated_truth = "present"
        scenario = "known target event with spectrally distinct distractor"
    elif kind == "absent_with_same_pitch_distractor":
        add_tone(distractor, query_hz, 3200, 9600, 0.42)
        estimated = [0.40 * d for d in distractor]
        mixture_truth = "ambiguous"
        estimated_truth = "absent"
        scenario = "target absent; distractor carries the queried pitch and leaks"
    elif kind == "two_occurrences_one_suppressed":
        target_intervals = [[2400, 5200], [9600, 13600]]
        add_tone(target, query_hz, *target_intervals[0], 0.38)
        add_tone(target, query_hz, *target_intervals[1], 0.38, phase=0.3)
        add_tone(distractor, 554.37, 1600, 14400, 0.24)
        estimated = [0.0 if 9000 <= i < 14500 else t + 0.18 * d
                     for i, (t, d) in enumerate(zip(target, distractor))]
        mixture_truth = "present"
        estimated_truth = "present"
        scenario = "two target occurrences; separator proxy suppresses the second"
    elif kind == "same_pitch_unison_nonidentifiable":
        target_intervals = [[3200, 10400]]
        add_tone(target, query_hz, *target_intervals[0], 0.25)
        add_tone(distractor, query_hz, *target_intervals[0], 0.25)
        estimated = [t + d for t, d in zip(target, distractor)]
        mixture_truth = "ambiguous"
        estimated_truth = "ambiguous"
        scenario = "phase-aligned same-pitch unison; source identity is not identifiable"
    else:
        raise ValueError(f"unknown synthetic case kind: {kind}")

    mixture = [t + d for t, d in zip(target, distractor)]
    paths = {}
    for name, samples in (("oracle_stem", target), ("distractor_stem", distractor),
                          ("mixture", mixture), ("estimated_stem", estimated)):
        filename = f"{case_id}.{name}.wav"
        digest = write_wav(outdir / filename, samples)
        paths[name] = {"path": filename, "sha256": digest}
    generator_sha256 = sha256(Path(__file__).read_bytes())
    estimate_config_sha256 = sha256(canonical_json({
        "schema_version": "mel-hear-025-synthetic-estimate-config-v0.1",
        "case_id": case_id,
        "kind": kind,
        "sample_rate_hz": SAMPLE_RATE,
    }))
    paths["estimated_stem"].update({
        "provenance_kind": "synthetic_failure_injection_proxy",
        "input_mixture_sha256": paths["mixture"]["sha256"],
        "producer_sha256": generator_sha256,
        "configuration_sha256": estimate_config_sha256,
        "prompt_sha256": sha256(b"mel-hear-025:no-prompt"),
    })

    return {
        "case_id": case_id,
        "source_group_id": f"master-{case_id}",
        "scenario": scenario,
        "query": {
            "property": "source_specific_pitch_event_presence",
            "target_role": "lead_source",
            "frequency_hz": query_hz,
            "sample_rate_hz": SAMPLE_RATE,
        },
        "reference": {
            "oracle_stem": {"status": "present" if target_intervals else "absent",
                            "intervals_samples": target_intervals},
            "mixture": {"status": mixture_truth,
                        "intervals_samples": target_intervals if mixture_truth == "present" else []},
            "estimated_stem": {"status": estimated_truth,
                                      "intervals_samples": target_intervals if estimated_truth == "present" else []},
        },
        "artifacts": paths,
    }


def generate(outdir: Path) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    cases = [
        make_case("MEL025-001", "present_distinct_sources", outdir),
        make_case("MEL025-002", "absent_with_same_pitch_distractor", outdir),
        make_case("MEL025-003", "two_occurrences_one_suppressed", outdir),
        make_case("MEL025-004", "same_pitch_unison_nonidentifiable", outdir),
    ]
    payload = {
        "schema_version": SCHEMA,
        "sample_rate_hz": SAMPLE_RATE,
        "sample_format": "PCM_S16LE_MONO",
        "duration_samples": DURATION_SAMPLES,
        "generator": "mel-hear-025-synthetic-generator-v0.1",
        "claim_boundary": (
            "All audio is deterministic synthetic test material. estimated_stem is a "
            "controlled failure-injection proxy, not a neural separator output."
        ),
        "cases": cases,
    }
    payload["manifest_sha256"] = sha256(canonical_json(payload))
    (outdir / "manifest.json").write_bytes(canonical_json(payload) + b"\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("mel-hear-025-generated"))
    args = parser.parse_args()
    manifest = generate(args.out)
    print(json.dumps({"manifest_sha256": manifest["manifest_sha256"],
                      "cases": len(manifest["cases"]),
                      "output": str(args.out)}, sort_keys=True))


if __name__ == "__main__":
    main()
