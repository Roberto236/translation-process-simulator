import unittest

import numpy as np

from translation_series.translation import (
    calibrate,
    make_margin,
    simulate,
    simulate_blocks,
    translate,
)


class JointTests(unittest.TestCase):
    def test_heavy_tail_requires_more_nodes(self):
        margin = make_margin({"family": "student_t", "df": 2.1})
        with self.assertRaisesRegex(ValueError, "quadrature misses variance"):
            calibrate([margin, margin], np.eye(2))

    def test_feasible_pairs_but_infeasible_triple(self):
        margin = make_margin({"family": "lognormal", "sigma": 1, "median": 1})
        target = np.full((3, 3), -0.30)
        np.fill_diagonal(target, 1)
        calibrate([margin] * 2, target[:2, :2])
        with self.assertRaisesRegex(ValueError, "latent correlation"):
            calibrate([margin] * 3, target)

    def test_tails_use_survival_quantiles(self):
        margin = make_margin({"family": "student_t", "df": 3})
        pair = translate(margin, [-9, 9])
        np.testing.assert_allclose(pair, [-1234263.14525938, 1234263.14525938], rtol=1e-9)
        with self.assertRaises(ValueError):
            make_margin({"family": "student_t", "df": 2})

    def test_block_boundaries(self):
        margins = [make_margin({"family": "normal", "mean": 1, "sd": 2})] * 2
        args = (margins, [[1, 0.3], [0.3, 1]], [0.4, 0.5], 27, 413)
        reference = simulate(*args)
        for n in (1, 4, 27, 50):
            blocks = list(simulate_blocks(*args, block_size=n))
            for col in (0, 1):
                np.testing.assert_array_equal(np.vstack([b[col] for b in blocks]), reference[col])
