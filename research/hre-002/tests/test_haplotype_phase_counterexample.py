# Copyright (C) 2026 Tristan Stoltz / Luminous Dynamics
# SPDX-License-Identifier: AGPL-3.0-or-later

import unittest

from scripts.haplotype_phase_counterexample import generate_report, simulate_once


class HaplotypePhaseCounterexampleTests(unittest.TestCase):
    def test_cis_and_trans_share_unphased_dosages(self):
        row = simulate_once(
            seed=1234,
            n=2000,
            cis_effect=0.8,
            noise_sd=1.0,
            phase_error_rate=0.0,
            interaction_present=True,
        )
        self.assertEqual(row["unphased_dosage_a_unique_values"], 1.0)
        self.assertEqual(row["unphased_dosage_b_unique_values"], 1.0)
        self.assertEqual(row["phase_label_accuracy"], 1.0)

    def test_phase_model_improves_on_unphased_when_cis_effect_exists(self):
        result = generate_report(replicates=100, n=3000, phase_error_rates=(0.0,))
        metrics = result["results"]["cis_effect_present"]["0.0"]
        self.assertGreater(metrics["relative_rmse_improvement"]["mean"], 0.02)

    def test_phase_information_loss_increases_with_phase_error(self):
        result = generate_report(replicates=100, n=3000, phase_error_rates=(0.0, 0.5))
        good = result["results"]["cis_effect_present"]["0.0"]["relative_rmse_improvement"]["mean"]
        unknown = result["results"]["cis_effect_present"]["0.5"]["relative_rmse_improvement"]["mean"]
        self.assertGreater(good, unknown)

    def test_no_cis_effect_is_negative_control(self):
        result = generate_report(replicates=100, n=3000, phase_error_rates=(0.0,))
        metric = result["results"]["no_cis_effect_negative_control"]["0.0"]
        self.assertLess(abs(metric["relative_rmse_improvement"]["mean"]), 0.03)

    def test_invalid_phase_error_rejected(self):
        with self.assertRaises(ValueError):
            simulate_once(1, 1000, 0.8, 1.0, 0.7, True)


if __name__ == "__main__":
    unittest.main()
