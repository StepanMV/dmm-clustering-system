"""Metadata transcribed from the clustering comparison table."""
import unittest

import src.algorithms
from src.util.algorithm_strategy_manager import AlgorithmStrategiesManager


class AlgorithmFeatureMetadataTests(unittest.TestCase):
    def test_comparison_table_features_are_complete(self):
        expected = {
            'birch_sk': ('Hierarchical', 1996, (True, False, False, False, True, False, True), 'High', 2, 'O(n)', 'Low', 'Numerical'),
            'birch_pyc': ('Hierarchical', 1996, (True, False, False, False, True, False, True), 'High', 2, 'O(n)', 'Low', 'Numerical'),
            'cure': ('Hierarchical', 1998, (True, True, False, False, True, True, True), 'High', 2, 'O(n² log n)', 'High', 'Numerical'),
            'rock': ('Hierarchical', 2000, (False, True, False, False, False, True, True), 'Middle', 2, 'O(n² log n)', 'High', 'Discrete'),
            'spectral_clustering_sk': ('Hierarchical', 2002, (False, False, False, False, False, False, True), 'Low', 1, 'O(n)', 'Low', 'Numerical'),
            'dbscan_sk': ('Density', 1996, (True, False, False, True, False, True, True), 'Middle', 2, 'O(n log n)', 'Middle', 'Numerical'),
            'denclue': ('Density', 1998, (True, True, False, True, True, True, False), 'Middle', 1, 'O(n²)', 'High', 'Numerical'),
            'optics_sk': ('Density', 1999, (True, False, False, True, True, True, True), 'Middle', 2, 'O(n²)', 'High', 'Numerical'),
            'meanshift_sk': ('Density', 2002, (False, False, False, True, True, True, True), 'Low', 2, '(kernel)', 'High', 'Discrete'),
            'predecon': ('Density', 2004, (True, False, False, False, True, True, True), 'Low', 4, 'O(d n²)', 'High', 'Numerical'),
            'denstream': ('Density', 2006, (True, False, True, True, True, True, False), 'High', 4, 'O(n)', 'Low', 'Numerical'),
            'bang': ('Grid', 1997, (True, True, False, True, True, False, True), 'Low', 2, 'O(n)', 'Low', 'Numerical'),
            'proclus': ('Grid', 1997, (True, True, False, False, True, False, False), 'Low', 2, 'O(n)', 'Low', 'Mixed'),
            'clique': ('Grid', 1998, (True, True, False, True, True, True, True), 'High', 2, 'O(n + k²)', 'Low', 'Numerical'),
            'fcm_pyc': ('Model', 1984, (False, False, False, False, False, False, False), 'Middle', 1, 'O(n)', 'Low', 'Numerical'),
            'fuzzy_cmeans': ('Model', 1984, (False, False, False, False, False, False, False), 'Middle', 1, 'O(n)', 'Low', 'Numerical'),
            'som_pyc': ('Model', 1999, (False, True, False, False, False, True, False), 'Low', 3, 'O(n² m)', 'High', 'Numerical'),
            'gaussian_mixture_sk': ('Model', 2000, (False, False, False, False, True, True, False), 'Low', 0, 'O(k t n²)', 'High', 'Numerical'),
            'kmeans_sk': ('Partitioning', 1967, (False, False, False, False, False, False, False), 'High', 2, 'O(n k d t)', 'Middle', 'Numerical'),
            'clarans': ('Partitioning', 2002, (True, False, False, True, True, True, True), 'Middle', 2, 'O(n² k)', 'High', 'Numerical'),
            'hpstream': ('Partitioning', 2004, (True, True, True, False, False, False, False), 'High', 0, 'O(n)', 'Low', 'Numerical'),
        }
        boolean_fields = ('large_dataset', 'high_dimensional', 'stream_data', 'spatial_data',
                          'handling_noise', 'arbitrary_shape', 'sequence_independent')
        available = AlgorithmStrategiesManager.available()
        for strategy_id, (category, year, flags, scale, count, complexity, complexity_class, data_type) in expected.items():
            if strategy_id not in available:
                # Optional third-party implementations are validated when installed.
                continue
            with self.subTest(strategy_id=strategy_id):
                features = AlgorithmStrategiesManager.get_description(strategy_id).features
                self.assertEqual(features.category, category)
                self.assertEqual(features.publication_year, year)
                self.assertEqual(tuple(getattr(features, field) for field in boolean_fields), flags)
                self.assertEqual((features.scalability, features.parameters, features.time_complexity,
                                  features.time_complexity_class, features.data_type),
                                 (scale, count, complexity, complexity_class, data_type))

    def test_implementation_backed_metadata_for_algorithms_absent_from_paper(self):
        # These values follow only behavior present in the local implementations:
        # batch-only entry points, numeric-array conversion, explicit hierarchical
        # linkage/grid processing, and HDBSCAN's direct noise labels.
        expected = {
            'agglomerative_sk': {'category': 'Hierarchical', 'stream_data': False,
                                 'sequence_independent': True, 'data_type': 'Numerical'},
            'balltree': {'category': 'Hierarchical', 'stream_data': False,
                         'sequence_independent': True, 'data_type': 'Numerical'},
            'hdbscan_sk': {'category': 'Density', 'stream_data': False,
                           'handling_noise': True, 'data_type': 'Numerical'},
            'kmedians_pyc': {'category': 'Partitioning', 'stream_data': False,
                             'data_type': 'Numerical'},
            'mbsas_pyc': {'stream_data': False, 'sequence_independent': False,
                          'data_type': 'Numerical'},
            'minibatchkmeans_sk': {'category': 'Partitioning', 'stream_data': False,
                                   'data_type': 'Numerical'},
            'spectral_biclustering_sk': {'stream_data': False, 'data_type': 'Numerical'},
            'vptree_bregman': {'category': 'Hierarchical', 'stream_data': False,
                                'sequence_independent': True, 'data_type': 'Numerical'},
            'waveclustering': {'category': 'Grid', 'high_dimensional': False,
                               'stream_data': False, 'arbitrary_shape': True,
                               'sequence_independent': True, 'data_type': 'Numerical'},
            'xmeans_pyc': {'category': 'Partitioning', 'stream_data': False,
                            'data_type': 'Numerical'},
        }
        all_fields = ('category', 'publication_year', 'large_dataset', 'high_dimensional',
                      'stream_data', 'spatial_data', 'handling_noise', 'arbitrary_shape',
                      'sequence_independent', 'scalability', 'parameters',
                      'time_complexity', 'time_complexity_class', 'data_type')
        for strategy_id, values in expected.items():
            with self.subTest(strategy_id=strategy_id):
                features = AlgorithmStrategiesManager.get_description(strategy_id).features
                for field in all_fields:
                    self.assertEqual(getattr(features, field), values.get(field), field)

    def test_all_registered_descriptions_and_parameters_are_in_russian(self):
        for strategy_id, strategy in AlgorithmStrategiesManager.available().items():
            with self.subTest(strategy_id=strategy_id):
                self.assertTrue(strategy.description.text_description.strip())
                self.assertRegex(strategy.description.text_description, r'[А-Яа-яЁё]')
                for parameter in strategy.params.values():
                    self.assertTrue(parameter.description.strip())
                    self.assertRegex(parameter.description, r'[А-Яа-яЁё]')


if __name__ == '__main__':
    unittest.main()
