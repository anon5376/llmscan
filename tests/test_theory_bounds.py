import json
import math
import unittest

from llmscan.watermark.theory import bounds


class Bounds(unittest.TestCase):
    def test_gaussian_tail_and_quantile_are_inverse(self):
        self.assertAlmostEqual(bounds.q(0.0), 0.5)
        self.assertAlmostEqual(bounds.q(1.6448536269514722), 0.05, places=9)
        for a in (0.5, 0.05, 1e-3, 1e-9):
            self.assertAlmostEqual(bounds.q(bounds.z_of(a)) / a, 1.0, places=6)

    def test_spread_spectrum_keyed_threshold_is_below_blind_threshold(self):
        r = bounds.spread_spectrum(1e8, 0.005, bits=64)
        self.assertLess(r["keyed_threshold_eps_over_sigma"], r["blind_threshold_eps_over_sigma"])
        self.assertLess(r["keyed_bit_error"], 1e-6)
        self.assertGreater(r["min_alpha_plus_beta"], 0.8)
        self.assertLessEqual(r["energy_test_power"], 1 - r["min_alpha_plus_beta"] + r["energy_test_alpha"] + 1e-9)

    def test_spread_spectrum_limits(self):
        none = bounds.spread_spectrum(1e6, 0.0)
        self.assertAlmostEqual(none["tv_upper_bound"], 0.0)
        self.assertAlmostEqual(none["energy_test_power"], 0.05, places=6)
        loud = bounds.spread_spectrum(1e6, 0.5)
        self.assertEqual(loud["tv_upper_bound"], 1.0)
        json.dumps(bounds.spread_spectrum(1e9, 1.0), allow_nan=False)
        self.assertGreater(loud["energy_test_power"], 0.999)

    def test_noise_removal_bounds_are_ordered_and_scale_with_sqrt_n(self):
        a, b = bounds.noise_removal(1e6, 1e-3, 1.0), bounds.noise_removal(4e6, 1e-3, 1.0)
        self.assertLess(a["sigma_mark_survives_below"], a["sigma_removal_certain_above"])
        self.assertAlmostEqual(b["sigma_removal_certain_above"] / a["sigma_removal_certain_above"], 2.0, places=6)
        self.assertAlmostEqual(a["blind_cost_ratio_needed"], 1e6 / (64 * math.log(2)), places=3)
        for r in (a, b, bounds.noise_removal(1e6, 1e-3, 1e-4)):
            self.assertLessEqual(r["identification_error_lower_bound"], r["identification_error_upper_bound"] + 1e-12)

    def test_requantization_z_channel(self):
        r = bounds.requantization(100, 0.01, 1.0)
        self.assertAlmostEqual(r["bit_error_deterministic_rounding"], 0.5 * 0.99 ** 100)
        self.assertGreater(r["bit_error_dithered_rounding"], r["bit_error_deterministic_rounding"])
        self.assertTrue(r["removed_exactly_if_host_on_grid"])
        self.assertFalse(bounds.requantization(100, 0.6, 1.0)["removed_exactly_if_host_on_grid"])

    def test_spike_threshold(self):
        r = bounds.spike(400, 900, 1.0)
        self.assertAlmostEqual(r["threshold"], math.sqrt(600.0))
        self.assertAlmostEqual(r["bulk_edge"], 50.0)
        below, above = bounds.spike(400, 900, 1.0, 10.0), bounds.spike(400, 900, 1.0, 60.0)
        self.assertFalse(below["visible"])
        self.assertTrue(above["visible"])
        self.assertGreater(above["top_singular_value"], above["bulk_edge"])

    def test_distillation_needs_ln_users_over_kl_tokens(self):
        r = bounds.distillation(1e-6, users=2.0 ** 64)
        self.assertAlmostEqual(r["tokens_below_which_error_at_least_half"] * 1e-6 / (64 * math.log(2)), 0.5, delta=0.05)

    def test_everything_is_json(self):
        import json
        for r in (bounds.spread_spectrum(1e6, 1e-3), bounds.noise_removal(1e6, 1e-3, 1.0), bounds.requantization(10, 0.1, 1.0),
                  bounds.spike(10, 20, 1.0, 5.0), bounds.dense_mark_ceiling(0.1, 10, 20), bounds.distillation(1e-5),
                  bounds.training_noise_fingerprint(1e6, 1.0)):
            json.dumps(r, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
