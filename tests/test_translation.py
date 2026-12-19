import unittest

import numpy as np

from translation_series.translation import (
    calibrate,
    make_margin,
    simulate,
    stationary_factors,
    translate,
)


class TranslationChecks(unittest.TestCase):
    def test_normal_pair(self):
        margins = [make_margin({"family": "normal", "mean": 2, "sd": 1})] * 2
        matrix, _ = calibrate(margins, [[1, 0.4], [0.4, 1]])
        self.assertAlmostEqual(matrix[0, 1], 0.4, places=8)
        np.testing.assert_allclose(translate(margins[0], [-9, 9]), [-7, 11])

    def test_lognormal_calibration_has_closed_form(self):
        margins = [make_margin({"family": "lognormal", "sigma": 0.7, "median": 2})] * 2
        target = 0.6
        matrix, _ = calibrate(margins, [[1, target], [target, 1]])
        self.assertAlmostEqual(matrix[0, 1], np.log1p(target * np.expm1(0.7**2)) / 0.7**2, places=7)
        with self.assertRaisesRegex(ValueError, "outside"):
            calibrate(margins, [[1, -0.8], [-0.8, 1]])

    def test_stationary_variance_and_dependence(self):
        margins = [make_margin({"family": "gamma", "shape": 3, "scale": 2})] * 2
        matrix, _ = calibrate(margins, [[1, 0.25], [0.25, 1]])
        sample, latent = simulate(margins, matrix, [0.6, 0.4], 40000, 120)
        np.testing.assert_allclose(latent.var(axis=0), 1, atol=0.04)
        self.assertAlmostEqual(np.corrcoef(sample.T)[0, 1], 0.25, delta=0.04)

    def test_innovation_covariance_can_be_indefinite(self):
        with self.assertRaisesRegex(ValueError, "innovation covariance"):
            stationary_factors(np.array([[1, 0.9], [0.9, 1]]), [0.9, -0.9])


if __name__ == "__main__":
    unittest.main()
