import unittest

from scripts.synthetic_counterexamples import (
    EffectModificationConfig,
    TaggingConfig,
    generate_report,
    run_effect_modification,
    run_ld_tagging,
)


class SyntheticCounterexampleTests(unittest.TestCase):
    def test_effect_modification_changes_marginal_but_not_conditional_base_effect(self):
        out = run_effect_modification(12345, 20000, EffectModificationConfig())
        low = out["background_low_modifier"]
        high = out["background_high_modifier"]
        self.assertGreater(high["marginal_variant_effect"], low["marginal_variant_effect"] + 0.20)
        self.assertAlmostEqual(low["conditional_variant_effect_at_M0"], 0.35, delta=0.04)
        self.assertAlmostEqual(high["conditional_variant_effect_at_M0"], 0.35, delta=0.04)
        self.assertAlmostEqual(low["interaction"], 0.50, delta=0.12)
        self.assertAlmostEqual(high["interaction"], 0.50, delta=0.12)

    def test_ld_changes_tag_association_not_causal_effect(self):
        out = run_ld_tagging(54321, 20000, TaggingConfig())
        high = out["cohort_A_high_ld"]
        low = out["cohort_B_low_ld"]
        self.assertGreater(high["marginal_tag_effect"], low["marginal_tag_effect"] + 0.20)
        self.assertAlmostEqual(high["causal_variant_effect_adjusted_for_tag"], 0.60, delta=0.05)
        self.assertAlmostEqual(low["causal_variant_effect_adjusted_for_tag"], 0.60, delta=0.05)
        self.assertAlmostEqual(high["residual_tag_effect_adjusted_for_causal_variant"], 0.0, delta=0.05)
        self.assertAlmostEqual(low["residual_tag_effect_adjusted_for_causal_variant"], 0.0, delta=0.05)

    def test_report_is_deterministic_and_declares_synthetic_status(self):
        first = generate_report(replicates=8, n=1000)
        second = generate_report(replicates=8, n=1000)
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "synthetic_only")

    def test_invalid_replicate_count_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_report(replicates=2, n=1000)


if __name__ == "__main__":
    unittest.main()
