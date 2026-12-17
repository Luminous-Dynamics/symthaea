from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_crypto_assurance.py"
SPEC = importlib.util.spec_from_file_location("validate_crypto_assurance", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class CryptoAssuranceValidatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "Cargo.toml").write_text("[workspace]\nmembers = []\n", encoding="utf-8")
        crate = self.root / "crates/core/symthaea-hdc-crypto"
        crate.mkdir(parents=True)
        (crate / "Cargo.toml").write_text(
            '[package]\nname = "symthaea-hdc-crypto"\nversion = "0.1.0"\n'
            '[features]\ndefault = []\ninsecure-experimental-crypto = []\n',
            encoding="utf-8",
        )
        (crate / "README.md").write_text(
            "# Quarantined insecure research code\n\n"
            "> Do not use for security or production.\n",
            encoding="utf-8",
        )
        source = self.root / "crates/core/symthaea-hdc-crypto/src/crypto.rs"
        source.parent.mkdir(parents=True)
        source.write_text(
            "#[cfg(test)]\nmod tests {\n"
            "    #[test]\n    fn attack_fixture_one() {}\n"
            "}\n",
            encoding="utf-8",
        )
        self.manifest_path = "docs/security/hdc-crypto-attack-fixtures.json"
        manifest_file = self.root / self.manifest_path
        manifest_file.parent.mkdir(parents=True)
        manifest = {
            "schema": MODULE.SCHEMA,
            "status": MODULE.EXPECTED_STATUS,
            "target_revision": "main:" + "a" * 40,
            "quarantine": {
                "crate": MODULE.PACKAGE_NAME,
                "path": "crates/core/symthaea-hdc-crypto",
                "lifecycle": "archived",
                "default_features": [],
                "production_allowed": False,
                "explicit_feature": "insecure-experimental-crypto",
            },
            "fixtures": [{
                "id": "TEST-001",
                "claim": "intentionally broken demo",
                "actual_property": "negative control",
                "attack_tests": [{
                    "source": "crates/core/symthaea-hdc-crypto/src/crypto.rs",
                    "test": "attack_fixture_one",
                }],
                "expected": "a test exists",
            }],
            "acceptance_rules": ["test fixture only"],
            "evidence_boundary": "This test does not claim a new discovery.",
        }
        manifest_file.write_text(json.dumps(manifest), encoding="utf-8")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_valid_quarantined_fixture_emits_deterministic_receipt(self) -> None:
        first = MODULE.validate_manifest(self.root, self.manifest_path)
        second = MODULE.validate_manifest(self.root, self.manifest_path)
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "preflight_passed")
        self.assertEqual(first["fixture_count"], 1)
        self.assertEqual(first["test_reference_count"], 1)
        self.assertGreater(first["cargo_workspace_scan"]["cargo_manifest_count"], 0)
        self.assertEqual(first["cargo_workspace_scan"]["external_reference_count"], 0)
        self.assertEqual(len(first["receipt_sha256"]), 64)
        receipt_schema = json.loads(
            (Path(__file__).resolve().parents[1] / "docs/security/schemas/crypto-assurance-preflight-receipt.schema.json")
            .read_text(encoding="utf-8")
        )
        self.assertEqual(receipt_schema["properties"]["schema"]["const"], first["schema"])
        self.assertTrue(set(receipt_schema["required"]).issubset(first.keys()))

    def test_missing_test_reference_fails(self) -> None:
        manifest_file = self.root / self.manifest_path
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        manifest["fixtures"][0]["attack_tests"][0]["test"] = "not_a_test"
        manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(MODULE.AssuranceValidationError, "Rust test function"):
            MODULE.validate_manifest(self.root, self.manifest_path)

    def test_quarantine_cannot_be_default_enabled(self) -> None:
        cargo = self.root / "crates/core/symthaea-hdc-crypto/Cargo.toml"
        cargo.write_text(
            '[package]\nname = "symthaea-hdc-crypto"\nversion = "0.1.0"\n'
            '[features]\ndefault = ["insecure-experimental-crypto"]\n'
            'insecure-experimental-crypto = []\n',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(MODULE.AssuranceValidationError, "default-feature-off"):
            MODULE.validate_manifest(self.root, self.manifest_path)

    def test_external_package_dependency_fails(self) -> None:
        consumer = self.root / "crates/consumer"
        consumer.mkdir(parents=True)
        (consumer / "Cargo.toml").write_text(
            '[package]\nname = "consumer"\nversion = "0.1.0"\n'
            '[dependencies]\nsymthaea-hdc-crypto = { path = "../core/symthaea-hdc-crypto" }\n',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(MODULE.AssuranceValidationError, "referenced by other Cargo packages"):
            MODULE.validate_manifest(self.root, self.manifest_path)

    def test_renamed_external_package_dependency_fails(self) -> None:
        consumer = self.root / "crates/consumer"
        consumer.mkdir(parents=True)
        (consumer / "Cargo.toml").write_text(
            '[package]\nname = "consumer"\nversion = "0.1.0"\n'
            '[dependencies.experimental_hdc] = {}\n',
            encoding="utf-8",
        )
        # Exercise the package-rename path directly with valid TOML.
        (consumer / "Cargo.toml").write_text(
            '[package]\nname = "consumer"\nversion = "0.1.0"\n'
            '[dependencies.experimental_hdc]\npackage = "symthaea-hdc-crypto"\n'
            'path = "../core/symthaea-hdc-crypto"\n',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(MODULE.AssuranceValidationError, "referenced by other Cargo packages"):
            MODULE.validate_manifest(self.root, self.manifest_path)

    def test_path_traversal_is_rejected(self) -> None:
        manifest_file = self.root / self.manifest_path
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        manifest["fixtures"][0]["attack_tests"][0]["source"] = "../../outside.rs"
        manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(MODULE.AssuranceValidationError, "escapes repository root"):
            MODULE.validate_manifest(self.root, self.manifest_path)


if __name__ == "__main__":
    unittest.main()
