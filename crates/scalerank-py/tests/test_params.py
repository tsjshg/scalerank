import unittest

import numpy as np

from scalerank import ScaleRank


class ParameterTests(unittest.TestCase):
    def test_invalid_parameters_rejected_before_fit(self):
        for name, values in {
            "pool_ratio": [0.5, 1, np.nan, np.inf],
            "per_point": [0],
            "n_cand": [0],
            "n_neg": [0],
            "kmax": [0],
            "n_components": [0, 9],
        }.items():
            for value in values:
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        ScaleRank(**{name: value})

    def test_minimum_counts_allow_training(self):
        x = np.random.default_rng(0).normal(size=(50, 8))
        model = ScaleRank(per_point=1, n_neg=1, n_cand=1, random_state=0, n_epochs=3)
        self.assertTrue(np.isfinite(model.fit_transform(x)).all())
        self.assertGreater(max(model.loss_history_), 0)
