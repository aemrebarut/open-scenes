"""Regression for the former blind spot: identical, smoothed, quantized and noisy motion."""

import unittest
import numpy as np
from scipy.ndimage import gaussian_filter1d
from fidelity import compare


class FidelityTest(unittest.TestCase):
    def test_reference_is_best_on_both_sides(self):
        t = np.arange(480) / 24
        phase = 2 * np.pi * (0.85 * t + 0.07 * np.sin(0.8 * t))
        q = 26 + 14 * np.cos(phase) + 6 * np.sin(2 * phase) + 2 * np.sin(4 * phase)

        def measured(x):
            return ({"knee_l": x, "knee_r": np.roll(x, 14)}, 24)

        source = measured(q)
        unchanged = compare(source, source)["channels"]["knee_l"]
        self.assertAlmostEqual(unchanged["phase_distance"], 0)
        noise = np.random.default_rng(7).normal(0, 3, len(t))
        for x in [gaussian_filter1d(q, 3), q + noise, np.round(q / 5) * 5]:
            record = compare(measured(x), source)["channels"]["knee_l"]
            self.assertGreater(
                record["phase_distance"], unchanged["phase_distance"] + 0.01
            )
            self.assertGreater(
                record["harmonic_distance"], unchanged["harmonic_distance"]
            )


if __name__ == "__main__":
    unittest.main()
