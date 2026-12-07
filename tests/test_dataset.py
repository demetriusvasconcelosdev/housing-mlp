from analysis.domain import split_observations
from analysis.datasets import demo
import unittest


class DatasetTest(unittest.TestCase):
    def test_missing_features(self):
        with self.assertRaises(ValueError):
            split_observations(demo().iloc[:0])

    def test_matching_labels(self):
        x, y = split_observations(demo())
        self.assertEqual(len(x), len(y))
        self.assertGreater(len(x), 0)
