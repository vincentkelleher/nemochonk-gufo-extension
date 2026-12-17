import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'tools'))
from compare import metrics


class TestMatched(unittest.TestCase):
    def test_shift(self):
        x = np.array([[0., 1., 2.], [1., 0., 5.]])
        m = metrics(x, x + 7, np.array([1, 2]))
        self.assertAlmostEqual(m['mean_kl'], 0.)
        self.assertAlmostEqual(m['ppl_ratio'], 1.)
        self.assertEqual(m['top1'], 1.)

    def test_wrong_order(self):
        m = metrics(np.array([[0., 2.]]), np.array([[2., 0.]]), np.array([1]))
        self.assertAlmostEqual(m['ppl_ratio'], np.exp(2))
        self.assertGreater(m['mean_kl'], 1.)
        self.assertEqual(m['top1'], 0.)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            metrics(np.array([[0., 1.]]), np.array([[np.inf, 0.]]), np.array([1]))


if __name__ == '__main__':
    unittest.main()
