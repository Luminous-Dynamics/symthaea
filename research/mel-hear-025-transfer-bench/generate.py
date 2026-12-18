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


LEGACY_V0_1_GENERATOR_SHA256 = "f3c43bfafb01df03a10aded4f6eec424e3bbbad82ae9b4197ec4bfa552c970a4"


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
    # Preserve the frozen v0.1 producer identity so the four-case reference
    # manifest remains byte-for-byte stable after the optional 12-target code
    # was added to this generator module.
    generator_sha256 = LEGACY_V0_1_GENERATOR_SHA256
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


TARGET_ROLE_PROFILES = [
    ("drums", 220.0, [[3200, 9600]], (1.0, 0.28, 0.08)),
    # Deliberate exact waveform collision with drums: these two source roles
    # are not separately identifiable from their mixture.
    ("bass", 220.0, [[3200, 9600]], (1.0, 0.28, 0.08)),
    ("vocals", 261.63, [[800, 3600]], (1.0, 0.18, 0.06)),
    ("piano", 293.66, [[2400, 5200], [9000, 12200]], (1.0, 0.48, 0.16)),
    ("acoustic_guitar", 329.63, [[500, 2800]], (1.0, 0.32, 0.10)),
    ("electric_guitar", 349.23, [[3500, 6500]], (1.0, 0.24, 0.12)),
    ("strings", 392.0, [[6000, 10000], [11000, 14800]], (1.0, 0.62, 0.30)),
    ("brass", 440.0, [[1500, 4300]], (1.0, 0.30, 0.20)),
    ("woodwinds", 493.88, [[4500, 7500]], (1.0, 0.16, 0.08)),
    ("synthesizer", 523.25, [[7500, 10500]], (1.0, 0.42, 0.25)),
    ("percussion", 587.33, [[10000, 14000]], (1.0, 0.22, 0.04)),
    ("other", 659.25, [[2500, 5500]], (1.0, 0.34, 0.12)),
]


def add_harmonic_source(
    buffer: list[float],
    frequency: float,
    intervals: list[list[int]],
    amplitude: float,
    partial_weights: tuple[float, ...],
    phase: float = 0.0,
) -> None:
    for start, end in intervals:
        for harmonic, weight in enumerate(partial_weights, start=1):
            add_tone(
                buffer,
                frequency * harmonic,
                start,
                end,
                amplitude * weight,
                phase=phase,
            )


def make_12_target_cases(outdir: Path, master_index: int = 0) -> list[dict]:
    """Create one complete 12-target view set over a synthetic master mixture.

    Master index changes the shared source signatures, event offsets and phase.
    The first two roles remain exactly co-linear within every master. These are
    deterministic conformance groups, not sampled real-world recordings.
    """
    sources: dict[str, list[float]] = {}
    role_intervals: dict[str, list[list[int]]] = {}
    role_frequency: dict[str, float] = {}
    role_weights: dict[str, tuple[float, ...]] = {}
    frequency_scale = 1.0 + 0.0065 * master_index
    time_shift = 53 * master_index
    shared_phase = 0.11 * master_index

    for role, base_frequency, base_intervals, weights in TARGET_ROLE_PROFILES:
        frequency = base_frequency * frequency_scale
        intervals = [
            [start + time_shift, end + time_shift]
            for start, end in base_intervals
        ]
        samples = silence()
        add_harmonic_source(
            samples, frequency, intervals, 0.055, weights, phase=shared_phase
        )
        sources[role] = samples
        role_intervals[role] = intervals
        role_frequency[role] = frequency
        role_weights[role] = weights

    mixture = [
        sum(source[index] for source in sources.values())
        for index in range(DURATION_SAMPLES)
    ]
    if master_index == 0:
        group_suffix = "001"
        mixture_name = "MEL025-12T-shared-mixture.wav"
        source_group_id = "master-MEL025-12TARGET-SHARED-MIXTURE"
    else:
        group_suffix = f"{master_index + 1:03d}"
        mixture_name = f"MEL025-12T-M{group_suffix}-shared-mixture.wav"
        source_group_id = f"master-MEL025-12TARGET-{group_suffix}"
    mixture_path = outdir / mixture_name
    mixture_sha256 = write_wav(mixture_path, mixture)
    generator_sha256 = sha256(Path(__file__).read_bytes())
    cases: list[dict] = []
    roles = [profile[0] for profile in TARGET_ROLE_PROFILES]

    for index, role in enumerate(roles):
        target = sources[role]
        distractor = [
            sum(
                source[position]
                for other_role, source in sources.items()
                if other_role != role
            )
            for position in range(DURATION_SAMPLES)
        ]
        estimated = list(target)
        collision_role = roles[1] if index == 0 else roles[0] if index == 1 else None
        if collision_role is not None:
            # Same-pitch, same-onset, same-envelope co-linear leakage. The
            # output can achieve very high SI-SDR while source identity stays
            # mathematically non-identifiable.
            partner = sources[collision_role]
            estimated = [left + right for left, right in zip(target, partner)]
        else:
            neighbor = sources[roles[(index + 1) % len(roles)]]
            estimated = [
                left + 0.18 * right for left, right in zip(target, neighbor)
            ]

        if role == "strings":
            # Failure injection: suppress the second target event while the
            # ground-truth source role still contains both events.
            for start, end in role_intervals[role][1:]:
                estimated[start:end] = [0.0] * (end - start)

        case_id = (
            f"MEL025-12T-{index + 1:03d}"
            if master_index == 0
            else f"MEL025-12T-M{group_suffix}-{index + 1:03d}"
        )
        oracle_name = f"{case_id}.oracle_stem.wav"
        distractor_name = f"{case_id}.distractor_stem.wav"
        estimated_name = f"{case_id}.estimated_stem.wav"
        oracle_sha = write_wav(outdir / oracle_name, target)
        distractor_sha = write_wav(outdir / distractor_name, distractor)
        estimated_sha = write_wav(outdir / estimated_name, estimated)

        config_sha = sha256(canonical_json({
            "schema_version": "mel-hear-028-multitarget-proxy-config-v0.1",
            "case_id": case_id,
            "target_role": role,
            "frequency_hz": role_frequency[role],
            "intervals_samples": role_intervals[role],
            "partial_weights": role_weights[role],
            "collision_role": collision_role,
            "suppressed_events": [1] if role == "strings" else [],
        }))
        estimated_artifact = {
            "path": estimated_name,
            "sha256": estimated_sha,
            "provenance_kind": "synthetic_failure_injection_proxy",
            "input_mixture_sha256": mixture_sha256,
            "producer_sha256": generator_sha256,
            "configuration_sha256": config_sha,
            "prompt_sha256": sha256(b"mel-hear-028:no-prompt"),
        }
        ambiguous = index in (0, 1)
        cases.append({
            "case_id": case_id,
            "source_group_id": source_group_id,
            "scenario": (
                f"12-target shared-mixture synthetic source-role cohort; target={role}; "
                + ("co-linear non-identifiable pair" if ambiguous else
                   "repeated-event suppression" if role == "strings" else
                   "cross-target leakage proxy")
            ),
            "query": {
                "property": "source_specific_pitch_event_presence",
                "target_role": role,
                "target_family": role,
                "frequency_hz": role_frequency[role],
                "sample_rate_hz": SAMPLE_RATE,
                "output_set_id": f"MEL025-12TARGET-OUTPUT-SET-{group_suffix}",
                "output_set_expected_target_count": len(TARGET_ROLE_PROFILES),
                "output_set_expected_target_roles": roles,
            },
            "reference": {
                "oracle_stem": {
                    "status": "present",
                    "intervals_samples": role_intervals[role],
                },
                "mixture": {
                    "status": "ambiguous" if ambiguous else "present",
                    "intervals_samples": [] if ambiguous else role_intervals[role],
                },
                "estimated_stem": {
                    "status": "ambiguous" if ambiguous else "present",
                    "intervals_samples": [] if ambiguous else role_intervals[role],
                },
            },
            "artifacts": {
                "oracle_stem": {"path": oracle_name, "sha256": oracle_sha},
                "distractor_stem": {"path": distractor_name, "sha256": distractor_sha},
                # Every target view binds the same exact full-mixture artifact.
                "mixture": {
                    "path": mixture_path.name,
                    "sha256": mixture_sha256,
                },
                "estimated_stem": estimated_artifact,
            },
        })
    return cases



def make_multi_master_cases(outdir: Path, master_count: int = 12) -> list[dict]:
    """Create complete 12-target output sets across deterministic master groups.

    Every master has a distinct waveform digest and source_group_id. These
    groups test cohort accounting and output-set lineage; they are not a
    substitute for independently recorded real source works.
    """
    if isinstance(master_count, bool) or not isinstance(master_count, int) or master_count < 1:
        raise ValueError("master_count must be a positive integer")
    return [
        case
        for master_index in range(master_count)
        for case in make_12_target_cases(outdir, master_index=master_index)
    ]


def generate(outdir: Path, include_multitarget: bool = False, include_multi_master: bool = False) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    cases = [
        make_case("MEL025-001", "present_distinct_sources", outdir),
        make_case("MEL025-002", "absent_with_same_pitch_distractor", outdir),
        make_case("MEL025-003", "two_occurrences_one_suppressed", outdir),
        make_case("MEL025-004", "same_pitch_unison_nonidentifiable", outdir),
    ]
    if include_multi_master and include_multitarget:
        raise ValueError("select either one shared 12-target output set or multi-master mode")
    if include_multi_master:
        cases.extend(make_multi_master_cases(outdir, master_count=12))
    elif include_multitarget:
        cases.extend(make_12_target_cases(outdir))
    payload = {
        "schema_version": SCHEMA,
        "sample_rate_hz": SAMPLE_RATE,
        "sample_format": "PCM_S16LE_MONO",
        "duration_samples": DURATION_SAMPLES,
        "generator": (
            "mel-hear-025-synthetic-generator-v0.1-plus-12-independent-synthetic-masters"
            if include_multi_master else
            "mel-hear-025-synthetic-generator-v0.1-plus-12-target-cohort"
            if include_multitarget else
            "mel-hear-025-synthetic-generator-v0.1"
        ),
        "claim_boundary": (
            "All audio is deterministic synthetic test material. estimated_stem is a "
            "controlled failure-injection proxy, not a neural separator output. The "
            "12-target role signatures are not realistic instrument recordings; all "
            "twelve target queries per output set share one synthetic master; multi-master "
            "mode creates twelve deterministic synthetic source groups, not twelve real "
            "independent recordings."
            if include_multi_master else
            "twelve target queries belong to one shared source-group mixture."
            if include_multitarget else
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
    parser.add_argument(
        "--include-multitarget",
        action="store_true",
        help="include one 12-target shared-mixture MEL-HEAR-028 cohort",
    )
    parser.add_argument(
        "--include-multi-master",
        action="store_true",
        help="include twelve deterministic 12-target synthetic master groups (MEL-HEAR-029)",
    )
    args = parser.parse_args()
    manifest = generate(
        args.out,
        include_multitarget=args.include_multitarget,
        include_multi_master=args.include_multi_master,
    )
    print(json.dumps({"manifest_sha256": manifest["manifest_sha256"],
                      "cases": len(manifest["cases"]),
                      "output": str(args.out)}, sort_keys=True))


if __name__ == "__main__":
    main()
