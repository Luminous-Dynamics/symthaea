from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
TRANSFER_ROOT = REPO_ROOT / "research" / "mel-hear-025-transfer-bench"
sys.path.insert(0, str(TRANSFER_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research" / "mel-hear-032-stem-edit-transfer"))

from generate import generate
from stem_edit_transfer import (
    audit_sidecar,
    build_synthetic_fixture,
    canonical_json,
    sha256_bytes,
    _find_output_set,
    _read_pcm16,
    _write_pcm16,
    _quantize_pcm16,
)


def reseal(sidecar: dict) -> dict:
    if "edit_operation" in sidecar and "protected_roles" in sidecar:
        sidecar["edit_request_sha256"] = sha256_bytes(canonical_json({
            "edit_operation": sidecar["edit_operation"],
            "protected_roles": sidecar["protected_roles"],
        }))
    sidecar["contract_sha256"] = sha256_bytes(
        canonical_json({key: value for key, value in sidecar.items() if key != "contract_sha256"})
    )
    return sidecar


def intervals_for_role(sidecar: dict, root: Path, role: str) -> list[list[int]]:
    manifest = json.loads(
        (root / sidecar["base_transfer_manifest_path"]).read_text(encoding="utf-8")
    )
    role_map, _, _, _ = _find_output_set(manifest, sidecar["output_set_id"])
    return role_map[role]["reference"]["oracle_stem"]["intervals_samples"]


def rewrite_remix(sidecar: dict, root: Path) -> None:
    roles = sidecar["expected_target_roles"]
    post = {record["role"]: record for record in sidecar["post_edit_stems"]}
    samples = {
        role: _read_pcm16(
            root / post[role]["path"],
            sidecar["sample_rate_hz"],
            sidecar["duration_samples"],
        )
        for role in roles
    }
    mix = [
        sum(samples[role][index] for role in roles)
        for index in range(sidecar["duration_samples"])
    ]
    name = "test-updated-remix.wav"
    digest = _write_pcm16(root / name, mix, sidecar["sample_rate_hz"])
    sidecar["post_edit_remix"] = {"path": name, "sha256": digest}
    reseal(sidecar)


class MelHear032Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.base_manifest = generate(cls.root, include_multi_master=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def setUp(self) -> None:
        self.sidecar = build_synthetic_fixture(self.root, target_role="piano")

    def test_valid_single_stem_edit_preserves_eleven_protected_roles(self) -> None:
        report = audit_sidecar(self.sidecar, self.root)
        self.assertEqual(report["decision"], "PASS")
        self.assertEqual(report["target_role"], "piano")
        self.assertEqual(report["protected_stem_preservation"]["protected_role_count"], 11)
        self.assertTrue(report["target_edit"]["exact_expected_transform"])
        self.assertEqual(report["target_edit"]["expected_gain_factor"], 0.5)
        self.assertTrue(report["remix_consistency"]["exact_sum_of_post_edit_stems"])
        self.assertEqual(report["query_identifiability"]["decision"], "PASS")

    def test_noop_preservation_perfect_but_target_edit_rejects(self) -> None:
        target = self.sidecar["edit_operation"]["target_role"]
        pre = next(record for record in self.sidecar["pre_edit_stems"] if record["role"] == target)
        post = next(record for record in self.sidecar["post_edit_stems"] if record["role"] == target)
        post["path"] = pre["path"]
        post["sha256"] = pre["sha256"]
        reseal(self.sidecar)
        report = audit_sidecar(self.sidecar, self.root)
        self.assertEqual(report["decision"], "REJECT")
        self.assertEqual(report["target_edit"]["decision"], "REJECT")
        self.assertEqual(report["protected_stem_preservation"]["decision"], "PASS")

    def test_wrong_target_role_rejects_and_marks_actual_target_as_protected(self) -> None:
        self.sidecar["edit_operation"]["target_role"] = "drums"
        self.sidecar["edit_operation"]["interval_samples"] = intervals_for_role(
            self.sidecar, self.root, "drums"
        )[0]
        self.sidecar["protected_roles"] = [
            role for role in self.sidecar["expected_target_roles"] if role != "drums"
        ]
        reseal(self.sidecar)
        report = audit_sidecar(self.sidecar, self.root)
        self.assertEqual(report["decision"], "REJECT")
        self.assertEqual(report["target_role"], "drums")
        self.assertEqual(report["target_edit"]["decision"], "REJECT")
        self.assertEqual(report["protected_stem_preservation"]["decision"], "REJECT")

    def test_protected_stem_mutation_rejects_even_if_remix_is_recomputed(self) -> None:
        protected_role = "bass"
        pre = next(record for record in self.sidecar["pre_edit_stems"] if record["role"] == protected_role)
        samples = _read_pcm16(
            self.root / pre["path"],
            self.sidecar["sample_rate_hz"],
            self.sidecar["duration_samples"],
        )
        samples[7000] = _quantize_pcm16(samples[7000] + 0.1)
        name = "MEL032-mutated-protected-bass.wav"
        digest = _write_pcm16(
            self.root / name, samples, self.sidecar["sample_rate_hz"]
        )
        post = next(record for record in self.sidecar["post_edit_stems"] if record["role"] == protected_role)
        post["path"] = name
        post["sha256"] = digest
        reseal(self.sidecar)
        rewrite_remix(self.sidecar, self.root)

        report = audit_sidecar(self.sidecar, self.root)
        self.assertEqual(report["decision"], "REJECT")
        self.assertEqual(report["protected_stem_preservation"]["decision"], "REJECT")
        self.assertFalse(
            next(
                role for role in report["protected_stem_preservation"]["roles"]
                if role["role"] == protected_role
            )["unchanged_exact_pcm"]
        )

    def test_wrong_edit_interval_rejects(self) -> None:
        original = self.sidecar["edit_operation"]["interval_samples"]
        alternatives = [
            interval for interval in intervals_for_role(self.sidecar, self.root, "piano")
            if interval != original
        ]
        if alternatives:
            self.sidecar["edit_operation"]["interval_samples"] = alternatives[0]
        else:
            start, end = original
            if end < self.sidecar["duration_samples"]:
                self.sidecar["edit_operation"]["interval_samples"] = [start, end + 1]
            elif start > 0:
                self.sidecar["edit_operation"]["interval_samples"] = [start - 1, end]
            else:
                self.sidecar["edit_operation"]["interval_samples"] = [start, end - 1]
        reseal(self.sidecar)
        report = audit_sidecar(self.sidecar, self.root)
        self.assertEqual(report["decision"], "REJECT")
        self.assertEqual(report["target_edit"]["decision"], "REJECT")

    def test_inconsistent_remix_rejects(self) -> None:
        ref = self.sidecar["post_edit_remix"]
        samples = _read_pcm16(
            self.root / ref["path"],
            self.sidecar["sample_rate_hz"],
            self.sidecar["duration_samples"],
        )
        samples[1000] = _quantize_pcm16(samples[1000] + 0.05)
        name = "MEL032-inconsistent-remix.wav"
        digest = _write_pcm16(self.root / name, samples, self.sidecar["sample_rate_hz"])
        self.sidecar["post_edit_remix"] = {"path": name, "sha256": digest}
        reseal(self.sidecar)
        report = audit_sidecar(self.sidecar, self.root)
        self.assertEqual(report["decision"], "REJECT")
        self.assertEqual(report["remix_consistency"]["decision"], "REJECT")

    def test_missing_protected_role_rejects_contract(self) -> None:
        self.sidecar["post_edit_stems"].pop()
        reseal(self.sidecar)
        with self.assertRaisesRegex(ValueError, "exactly 12 roles"):
            audit_sidecar(self.sidecar, self.root)

    def test_stale_base_manifest_digest_rejects(self) -> None:
        self.sidecar["base_transfer_manifest_sha256"] = "0" * 64
        reseal(self.sidecar)
        with self.assertRaisesRegex(ValueError, "base transfer manifest identity"):
            audit_sidecar(self.sidecar, self.root)

    def test_source_group_substitution_rejects(self) -> None:
        self.sidecar["source_group_id"] = "different-master"
        reseal(self.sidecar)
        with self.assertRaisesRegex(ValueError, "lineage mismatch"):
            audit_sidecar(self.sidecar, self.root)

    def test_nonidentifiable_collinear_drums_abstain_not_pass(self) -> None:
        sidecar = build_synthetic_fixture(self.root, target_role="drums")
        report = audit_sidecar(sidecar, self.root)
        self.assertEqual(report["target_edit"]["decision"], "PASS")
        self.assertEqual(report["protected_stem_preservation"]["decision"], "PASS")
        self.assertEqual(report["remix_consistency"]["decision"], "PASS")
        self.assertEqual(report["query_identifiability"]["decision"], "ABSTAIN")
        self.assertEqual(report["decision"], "ABSTAIN")

    def test_separator_checkpoint_or_configuration_substitution_rejects(self) -> None:
        self.sidecar["separator_receipts"][0]["configuration_sha256"] = "f" * 64
        reseal(self.sidecar)
        with self.assertRaisesRegex(ValueError, "separator receipt does not match"):
            audit_sidecar(self.sidecar, self.root)

    def test_edit_request_digest_mismatch_rejects(self) -> None:
        self.sidecar["edit_operation"]["gain_factor"] = 0.25
        # Re-seal the outer contract but deliberately leave the inner intent
        # digest stale, isolating the edit-request binding negative control.
        self.sidecar["contract_sha256"] = sha256_bytes(
            canonical_json({
                key: value
                for key, value in self.sidecar.items()
                if key != "contract_sha256"
            })
        )
        with self.assertRaisesRegex(ValueError, "edit request digest"):
            audit_sidecar(self.sidecar, self.root)

    def test_contract_mutation_requires_reseal_and_source_identity(self) -> None:
        self.sidecar["output_set_id"] = "other-output-set"
        with self.assertRaisesRegex(ValueError, "contract digest mismatch"):
            audit_sidecar(self.sidecar, self.root)

    def test_engine_configuration_digest_must_bind_operation(self) -> None:
        self.sidecar["edit_engine"]["configuration_sha256"] = "f" * 64
        reseal(self.sidecar)
        with self.assertRaisesRegex(ValueError, "edit engine configuration"):
            audit_sidecar(self.sidecar, self.root)

    def test_synthetic_engine_and_execution_receipt_must_match_frozen_fixture(self) -> None:
        self.sidecar["edit_engine"]["engine_sha256"] = "e" * 64
        reseal(self.sidecar)
        with self.assertRaisesRegex(ValueError, "synthetic edit engine identity"):
            audit_sidecar(self.sidecar, self.root)

        self.sidecar = build_synthetic_fixture(self.root, target_role="piano")
        self.sidecar["edit_engine"]["execution_receipt_sha256"] = "d" * 64
        reseal(self.sidecar)
        with self.assertRaisesRegex(ValueError, "synthetic edit execution receipt"):
            audit_sidecar(self.sidecar, self.root)

    def test_query_identifiability_declaration_must_match_parent_reference(self) -> None:
        self.sidecar["query_identifiability"] = "non_identified_in_declared_fixture"
        reseal(self.sidecar)
        with self.assertRaisesRegex(ValueError, "query-identifiability state"):
            audit_sidecar(self.sidecar, self.root)

    def test_report_never_claims_real_model_or_human_validation(self) -> None:
        report = audit_sidecar(self.sidecar, self.root)
        self.assertEqual(report["claim_boundary"].split(";")[0], "synthetic contract fixture only")
        self.assertIn("do not authenticate", report["claim_boundary"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
