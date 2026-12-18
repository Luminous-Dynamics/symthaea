#!/usr/bin/env python3
"""Attach one externally produced separator stem to a MEL-HEAR-025 manifest.

This helper records exact input/model/configuration/prompt lineage. It does not
verify that the declared model produced the file; trusted execution/authority
receipts remain a separate admission requirement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def attach(manifest_path: Path, case_id: str, input_wav: Path, out_name: str,
           producer_sha256: str, configuration_sha256: str,
           prompt_sha256: str, output_manifest: Path) -> dict[str, Any]:
    for name, value in (("producer", producer_sha256), ("configuration", configuration_sha256), ("prompt", prompt_sha256)):
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{name} digest must be lowercase SHA-256")
    manifest = json.loads(manifest_path.read_text())
    matches = [c for c in manifest["cases"] if c["case_id"] == case_id]
    if len(matches) != 1:
        raise ValueError("case_id missing or duplicated")
    if not input_wav.is_file():
        raise ValueError("input separator WAV does not exist")
    if Path(out_name).is_absolute() or ".." in Path(out_name).parts or Path(out_name).name != out_name:
        raise ValueError("out_name must be a simple filename")
    root = manifest_path.parent
    output_path = root / out_name
    if output_path.exists() and output_path.resolve() != input_wav.resolve():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    if output_path.resolve() != input_wav.resolve():
        shutil.copyfile(input_wav, output_path)
    case = matches[0]
    case["artifacts"]["estimated_stem"] = {
        "path": out_name,
        "sha256": digest(output_path.read_bytes()),
        "provenance_kind": "external_separator",
        "input_mixture_sha256": case["artifacts"]["mixture"]["sha256"],
        "producer_sha256": producer_sha256,
        "configuration_sha256": configuration_sha256,
        "prompt_sha256": prompt_sha256,
    }
    manifest.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = digest(canonical(manifest))
    output_manifest.write_bytes(canonical(manifest) + b"\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("case_id")
    parser.add_argument("input_wav", type=Path)
    parser.add_argument("--out-name", required=True)
    parser.add_argument("--producer-sha256", required=True)
    parser.add_argument("--configuration-sha256", required=True)
    parser.add_argument("--prompt-sha256", required=True)
    parser.add_argument("--out-manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = attach(args.manifest, args.case_id, args.input_wav, args.out_name,
                      args.producer_sha256, args.configuration_sha256,
                      args.prompt_sha256, args.out_manifest)
    print(json.dumps({"case_id": args.case_id,
                      "estimated_stem_sha256": next(c for c in manifest["cases"] if c["case_id"] == args.case_id)["artifacts"]["estimated_stem"]["sha256"],
                      "manifest_sha256": manifest["manifest_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
