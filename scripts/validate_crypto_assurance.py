#!/usr/bin/env python3
"""Validate Symthaea's quarantined HDC cryptographic attack-fixture manifest.

This checks provenance, source/test references, and quarantine boundaries. It
does not execute attacks and does not claim a construction is secure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

SCHEMA = "symthaea.hdc-crypto-attack-fixtures.v1"
EXPECTED_STATUS = "research-only-known-broken-fixtures"
PACKAGE_NAME = "symthaea-hdc-crypto"
DEFAULT_MANIFEST = "docs/security/hdc-crypto-attack-fixtures.json"
SKIP_DIRS = {".git", "target", ".venv", "node_modules", "__pycache__"}
DEPENDENCY_TABLES = {
    "dependencies",
    "dev-dependencies",
    "build-dependencies",
    "workspace.dependencies",
    "workspace.dev-dependencies",
    "workspace.build-dependencies",
}


class AssuranceValidationError(Exception):
    """Raised when the fixture manifest or quarantine contract is invalid."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    ).encode("utf-8")


def resolve_inside(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise AssuranceValidationError(f"path escapes repository root: {relative}") from exc
    if not candidate.is_file():
        raise AssuranceValidationError(f"referenced file does not exist: {relative}")
    return candidate


def find_dependency_references(value: Any, package_name: str, path: str = "") -> list[str]:
    """Find direct or renamed references in Cargo dependency tables."""
    found: list[str] = []
    if not isinstance(value, dict):
        return found

    in_dependency_table = path in DEPENDENCY_TABLES or (
        path.startswith("target.")
        and path.rsplit(".", 1)[-1] in {
            "dependencies", "dev-dependencies", "build-dependencies"
        }
    )
    if in_dependency_table:
        for alias, declaration in value.items():
            if alias == package_name:
                found.append(f"{path}.{alias}")
            if isinstance(declaration, dict) and declaration.get("package") == package_name:
                found.append(f"{path}.{alias}.package")

    for key, child in value.items():
        next_path = f"{path}.{key}" if path else key
        found.extend(find_dependency_references(child, package_name, next_path))
    return found


def scan_for_consumers(root: Path, quarantine_dir: Path) -> tuple[list[str], dict[str, str]]:
    offenders: list[str] = []
    cargo_hashes: dict[str, str] = {}
    for current, dirs, files in os.walk(root):
        dirs[:] = [name for name in dirs if name not in SKIP_DIRS]
        current_path = Path(current).resolve()
        if current_path == quarantine_dir.resolve() or quarantine_dir.resolve() in current_path.parents:
            continue
        if "Cargo.toml" not in files:
            continue
        cargo_path = current_path / "Cargo.toml"
        try:
            cargo_bytes = cargo_path.read_bytes()
            parsed = tomllib.loads(cargo_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            relative = cargo_path.relative_to(root).as_posix()
            raise AssuranceValidationError(f"cannot parse {relative}: {exc}") from exc
        relative = cargo_path.relative_to(root).as_posix()
        cargo_hashes[relative] = sha256(cargo_bytes)
        for reference in find_dependency_references(parsed, PACKAGE_NAME):
            offenders.append(f"{relative}:{reference}")
    return sorted(set(offenders)), dict(sorted(cargo_hashes.items()))


def git_head(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def validate_manifest(root: Path, manifest_relative: str = DEFAULT_MANIFEST) -> dict[str, Any]:
    root = root.resolve()
    manifest_path = resolve_inside(root, manifest_relative)
    manifest_bytes = manifest_path.read_bytes()
    try:
        manifest = json.loads(manifest_bytes)
    except json.JSONDecodeError as exc:
        raise AssuranceValidationError(f"invalid manifest JSON: {exc}") from exc

    if manifest.get("schema") != SCHEMA:
        raise AssuranceValidationError(f"unexpected schema: {manifest.get('schema')!r}")
    if manifest.get("status") != EXPECTED_STATUS:
        raise AssuranceValidationError(f"unexpected fixture status: {manifest.get('status')!r}")

    quarantine = manifest.get("quarantine")
    if not isinstance(quarantine, dict):
        raise AssuranceValidationError("quarantine object is required")
    if quarantine.get("crate") != PACKAGE_NAME:
        raise AssuranceValidationError("quarantine crate name mismatch")
    if quarantine.get("production_allowed") is not False:
        raise AssuranceValidationError("quarantined crate must set production_allowed=false")
    if quarantine.get("default_features") != []:
        raise AssuranceValidationError("quarantined crate must declare no default features")
    if quarantine.get("explicit_feature") != "insecure-experimental-crypto":
        raise AssuranceValidationError("explicit opt-in feature name mismatch")

    crate_relative = quarantine.get("path")
    if not isinstance(crate_relative, str) or not crate_relative:
        raise AssuranceValidationError("quarantine.path is required")
    crate_dir = (root / crate_relative).resolve()
    try:
        crate_dir.relative_to(root)
    except ValueError as exc:
        raise AssuranceValidationError("quarantine path escapes repository root") from exc

    cargo_path = resolve_inside(root, f"{crate_relative}/Cargo.toml")
    readme_path = resolve_inside(root, f"{crate_relative}/README.md")
    try:
        crate_manifest = tomllib.loads(cargo_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise AssuranceValidationError(f"invalid quarantined Cargo.toml: {exc}") from exc

    if crate_manifest.get("package", {}).get("name") != PACKAGE_NAME:
        raise AssuranceValidationError("Cargo package name does not match quarantined package")
    if crate_manifest.get("features", {}).get("default", []) != []:
        raise AssuranceValidationError("insecure research crate must remain default-feature-off")
    if "insecure-experimental-crypto" not in crate_manifest.get("features", {}):
        raise AssuranceValidationError("explicit insecure-experimental-crypto feature is missing")

    readme = readme_path.read_text(encoding="utf-8")
    if (
        "Quarantined insecure research code" not in readme
        or "Do not use for security or production" not in readme
    ):
        raise AssuranceValidationError("quarantine README warning is missing or weakened")

    fixtures = manifest.get("fixtures")
    if not isinstance(fixtures, list) or not fixtures:
        raise AssuranceValidationError("fixtures must be a non-empty array")

    ids: set[str] = set()
    source_hashes: dict[str, str] = {}
    validated_tests: list[dict[str, str]] = []
    for fixture in fixtures:
        if not isinstance(fixture, dict):
            raise AssuranceValidationError("every fixture must be an object")
        fixture_id = fixture.get("id")
        if not isinstance(fixture_id, str) or not fixture_id or fixture_id in ids:
            raise AssuranceValidationError(f"missing or duplicate fixture id: {fixture_id!r}")
        ids.add(fixture_id)

        tests = fixture.get("attack_tests")
        if not isinstance(tests, list) or not tests:
            raise AssuranceValidationError(f"{fixture_id}: attack_tests must be non-empty")
        seen: set[tuple[str, str]] = set()
        for item in tests:
            if not isinstance(item, dict):
                raise AssuranceValidationError(f"{fixture_id}: attack test entry must be an object")
            source_relative = item.get("source")
            test_name = item.get("test")
            if not isinstance(source_relative, str) or not isinstance(test_name, str):
                raise AssuranceValidationError(f"{fixture_id}: source and test are required strings")
            key = (source_relative, test_name)
            if key in seen:
                raise AssuranceValidationError(f"{fixture_id}: duplicate test reference {key}")
            seen.add(key)

            source_path = resolve_inside(root, source_relative)
            source_bytes = source_path.read_bytes()
            source_text = source_bytes.decode("utf-8")
            pattern = re.compile(
                r"#\[(?:tokio::)?test\]\s*(?:#\[[^\]]+\]\s*)*(?:pub\s+)?fn\s+"
                + re.escape(test_name)
                + r"\s*\("
            )
            if not pattern.search(source_text):
                raise AssuranceValidationError(
                    f"{fixture_id}: Rust test function or #[test] attribute missing: "
                    f"{source_relative}::{test_name}"
                )
            source_hashes[source_relative] = sha256(source_bytes)
            validated_tests.append({
                "fixture_id": fixture_id,
                "source": source_relative,
                "test": test_name,
            })

    target_revision = manifest.get("target_revision")
    if (
        not isinstance(target_revision, str)
        or not re.fullmatch(r"[^:]+:[0-9a-f]{40}", target_revision)
    ):
        raise AssuranceValidationError("target_revision must be branch-or-ref plus a full 40-hex commit")

    consumers, cargo_hashes = scan_for_consumers(root, crate_dir)
    if consumers:
        raise AssuranceValidationError(
            "quarantined crypto crate is referenced by other Cargo packages: " + ", ".join(consumers)
        )

    boundary = manifest.get("evidence_boundary")
    if not isinstance(boundary, str) or not boundary.strip():
        raise AssuranceValidationError("evidence_boundary must explicitly qualify existing evidence")

    receipt: dict[str, Any] = {
        "schema": "symthaea.crypto-assurance-preflight-receipt.v1",
        "status": "preflight_passed",
        "repository_head": git_head(root),
        "manifest_path": manifest_relative,
        "manifest_sha256": sha256(manifest_bytes),
        "quarantine": {
            "crate": PACKAGE_NAME,
            "cargo_manifest_sha256": sha256(cargo_path.read_bytes()),
            "readme_sha256": sha256(readme_path.read_bytes()),
            "production_allowed": False,
            "default_features": [],
        },
        "fixture_count": len(fixtures),
        "test_reference_count": len(validated_tests),
        "source_sha256": dict(sorted(source_hashes.items())),
        "validated_tests": sorted(
            validated_tests, key=lambda item: (item["fixture_id"], item["source"], item["test"])
        ),
        "cargo_workspace_scan": {
            "status": "passed",
            "external_reference_count": 0,
            "cargo_manifest_count": len(cargo_hashes),
            "cargo_manifest_sha256": cargo_hashes,
        },
        "evidence_boundary": boundary,
    }
    receipt["receipt_sha256"] = sha256(canonical_json(receipt))
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--preflight", action="store_true", help="validate provenance only")
    parser.add_argument("--json", action="store_true", help="print deterministic receipt JSON")
    args = parser.parse_args(argv)

    try:
        receipt = validate_manifest(args.root, args.manifest)
    except AssuranceValidationError as exc:
        print(f"CRYPTO_ASSURANCE_PREFLIGHT_FAILED: {exc}", file=sys.stderr)
        return 1

    serialized = json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    if args.receipt:
        target = args.receipt if args.receipt.is_absolute() else args.root / args.receipt
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(serialized, encoding="utf-8")
    if args.json:
        print(serialized, end="")
    else:
        print(
            "CRYPTO_ASSURANCE_PREFLIGHT_PASSED "
            f"fixtures={receipt['fixture_count']} "
            f"tests={receipt['test_reference_count']} "
            f"receipt_sha256={receipt['receipt_sha256']}"
        )
    if not args.preflight:
        print("Use scripts/run_hdc_crypto_attack_fixtures.sh to execute the preserved Rust tests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
