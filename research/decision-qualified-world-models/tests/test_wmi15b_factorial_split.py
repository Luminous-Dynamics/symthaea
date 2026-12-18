import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from wmi15b_factorial_split import build_manifest, validate


class Wmi15bSplitTests(unittest.TestCase):
    def test_factorial_counts_and_coverage(self):
        manifest = build_manifest()
        self.assertEqual(manifest["composition_count"], 16)
        self.assertEqual(manifest["train_count"], 8)
        self.assertEqual(manifest["test_count"], 8)
        validate(manifest)

    def test_test_compositions_are_unseen(self):
        manifest = build_manifest()
        self.assertTrue(manifest["checks"]["all_test_compositions_unseen"])
        self.assertTrue(manifest["checks"]["every_pairwise_combination_seen_in_train"])

    def test_rejects_tampered_coverage(self):
        manifest = build_manifest()
        manifest["checks"]["every_pairwise_combination_seen_in_train"] = False
        with self.assertRaises(ValueError):
            validate(manifest)

    def test_rejects_count_mismatch(self):
        manifest = build_manifest()
        manifest["composition_count"] += 1
        with self.assertRaises(ValueError):
            validate(manifest)


if __name__ == "__main__":
    unittest.main()
