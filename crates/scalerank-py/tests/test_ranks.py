import unittest

import numpy as np

from scalerank import rank_estimates


class RankTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(50, dtype=np.float64)[:, None]
        self.i = np.array([0, 0], dtype=np.int64)
        self.j = np.array([1, 10], dtype=np.int64)

    def test_default_kmax_on_small_inputs(self):
        np.testing.assert_array_equal(rank_estimates(self.x, self.i, self.j), [1, 10])
        np.testing.assert_array_equal(
            rank_estimates(self.x[:3], self.i[:1], self.j[:1]), [1]
        )

    def test_invalid_pairs(self):
        for i, j in [(self.i, self.j[:1]), (self.i - 1, self.j), (self.i, self.j + 40)]:
            with self.subTest(i=i, j=j), self.assertRaises(ValueError):
                rank_estimates(self.x, i, j, kmax=10)

    def test_invalid_table_parameters(self):
        with self.assertRaises(ValueError):
            rank_estimates(self.x[:2], self.i[:1], self.j[:1])
        for options in [dict(kmax=0), dict(pool_ratio=1), dict(pool_ratio=np.inf)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                rank_estimates(self.x, self.i, self.j, **options)
