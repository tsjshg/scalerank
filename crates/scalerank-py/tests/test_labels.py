import unittest

import numpy as np

from scalerank import evaluate


class LabelTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(0).normal(size=(50, 8))
        self.labels = np.arange(50, dtype=np.int64) % 2

    def accuracy(self, labels):
        return evaluate(self.x, self.x[:, :2], labels)[0]["knn_acc_loo"]

    def test_accuracy_is_invariant_under_relabeling(self):
        expected = self.accuracy(self.labels)
        self.assertLess(expected, 1.0)
        for labels in [self.labels * 2**32, self.labels - 1, self.labels + 2**62]:
            with self.subTest(labels=labels):
                self.assertEqual(self.accuracy(labels), expected)

    def test_label_count_must_match_rows(self):
        for n in (49, 51):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "labels"):
                self.accuracy(np.zeros(n, dtype=np.int64))
