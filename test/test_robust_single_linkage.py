"""Regression tests for the current Robust Single-Linkage strategy."""
import unittest

import numpy as np
from sklearn.datasets import make_blobs

import src.algorithms
from src.algorithms.robust_single_linkage import RobustSingleLinkageStrategy
from src.core.algorithm_strategy_manager import AlgorithmStrategiesManager


class RobustSingleLinkageTests(unittest.TestCase):
    def setUp(self):
        self.strategy = AlgorithmStrategiesManager.create('robust_single_linkage')
        self.config = AlgorithmStrategiesManager.create_config('robust_single_linkage').parameters

    def test_registered_with_russian_metadata(self):
        self.assertIsInstance(self.strategy, RobustSingleLinkageStrategy)
        self.assertIn('k', self.config)
        self.assertRegex(self.strategy.description.text_description, r'[А-Яа-яЁё]')

    def test_separates_blobs_and_is_reproducible(self):
        points, _ = make_blobs(n_samples=90, centers=3, cluster_std=.2, random_state=42)
        first = self.strategy.cluster_points(points, self.config)
        second = self.strategy.cluster_points(points, self.config)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (90,))
        self.assertGreaterEqual(len(np.unique(first)), 2)

    def test_gamma_marks_small_components_as_noise(self):
        points = np.array([[0., 0.], [0.01, 0.], [10., 10.]])
        config = dict(self.config, cut=.5, gamma=2)
        labels = self.strategy.cluster_points(points, config)
        self.assertEqual(labels[-1], -1)

    def test_image_contract(self):
        points, _ = make_blobs(n_samples=40, centers=2, random_state=7)
        labels = self.strategy.cluster_image(points, self.config)
        self.assertEqual(labels.shape, (40,))
        self.assertTrue(np.issubdtype(labels.dtype, np.integer))

    def test_identical_points_connect_at_zero_cut(self):
        points = np.array([[0., 0.], [0., 0.], [5., 5.], [5., 5.]])
        config = dict(self.config, k=1, cut=0., gamma=2, normalize=False)
        labels = self.strategy.cluster_points(points, config)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertNotEqual(labels[0], labels[2])
        self.assertNotIn(-1, labels)

    def test_cut_and_gamma_have_expected_partition(self):
        points = np.array([[0., 0.], [.01, 0.], [10., 10.]])
        config = dict(self.config, k=1, cut=.1, gamma=2, normalize=False)
        np.testing.assert_array_equal(self.strategy.cluster_points(points, config), [0, 0, -1])

    def test_invalid_parameters_are_rejected_without_coercion(self):
        points = np.array([[0., 0.], [1., 1.]])
        for name, value in (('k', 1.5), ('k', True), ('gamma', -.1),
                            ('alpha', np.nan), ('cut', np.inf), ('cut', -1)):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                self.strategy.cluster_points(points, dict(self.config, **{name: value}))

    def test_single_sample_gamma_filter(self):
        points = np.array([[1., 2.]])
        np.testing.assert_array_equal(self.strategy.cluster_points(points, self.config), [0])
        np.testing.assert_array_equal(
            self.strategy.cluster_points(points, dict(self.config, gamma=2)), [-1])

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(ValueError):
            self.strategy.cluster_points(np.array([]), self.config)
        with self.assertRaises(ValueError):
            self.strategy.cluster_points(np.array([[np.nan, 1.]]), self.config)


if __name__ == '__main__':
    unittest.main()
