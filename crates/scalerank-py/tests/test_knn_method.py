import unittest

import numpy as np

from scalerank import ScaleRank


class KnnMethodTests(unittest.TestCase):
    def test_method_and_seed(self):
        x = np.random.default_rng(1).normal(size=(512, 32))

        def embed(**kwargs):
            return ScaleRank(random_state=42, kmax=8, n_epochs=3, **kwargs).fit_transform(x)

        exact = embed()
        np.testing.assert_array_equal(exact, embed(knn_method="exact"))
        approx = embed(knn_method="nndescent")
        self.assertTrue(np.isfinite(approx).all())
        self.assertFalse(np.array_equal(exact, approx))
        np.testing.assert_array_equal(approx, embed(knn_method="nndescent"))

    def test_small_input_with_density(self):
        x = np.arange(8, dtype=np.float64).reshape(4, 2)
        model = ScaleRank(knn_method="nndescent", random_state=0, n_epochs=3, dens_lambda=1)
        self.assertTrue(np.isfinite(model.fit_transform(x)).all())

    def test_invalid_method_and_data(self):
        with self.assertRaisesRegex(ValueError, "knn_method"):
            ScaleRank(knn_method="unknown")
        for value in (np.nan, np.inf, 1e30):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ScaleRank(knn_method="nndescent").fit_transform(np.full((4, 2), value))
