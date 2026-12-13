"""Metadata transcribed from the clustering comparison table."""
import unittest

import src.algorithms
from src.core.algorithm_strategy_manager import AlgorithmStrategiesManager


class AlgorithmFeatureMetadataTests(unittest.TestCase):
    def test_comparison_table_features_are_complete(self):
        expected = {
            'birch_sk': ('Hierarchical', 1996, (True, False, False, False, True, False, True), 'High', 2, 'O(n)', 'Low', 'Numerical'),
            'birch_pyc': ('Hierarchical', 1996, (True, False, False, False, True, False, True), 'High', 2, 'O(n)', 'Low', 'Numerical'),
            'cure': ('Hierarchical', 1998, (True, True, False, False, True, True, True), 'High', 2, 'O(n² log n)', 'High', 'Numerical'),
            'rock': ('Hierarchical', 2000, (False, True, False, False, False, True, True), 'Intermediate', 2, 'O(n² log n)', 'High', 'Discrete'),
            'spectral_clustering_sk': ('Hierarchical', 2002, (False, False, False, False, False, False, True), 'Low', 1, 'O(n)', 'Low', 'Numerical'),
            'dbscan_sk': ('Density', 1996, (True, False, False, True, False, True, True), 'Intermediate', 2, 'O(n log n)', 'Intermediate', 'Numerical'),
            'denclue': ('Density', 1998, (True, True, False, True, True, True, False), 'Intermediate', 1, 'O(n²)', 'High', 'Numerical'),
            'optics_sk': ('Density', 1999, (True, False, False, True, True, True, True), 'Intermediate', 2, 'O(n²)', 'High', 'Numerical'),
            'meanshift_sk': ('Density', 2002, (False, False, False, True, True, True, True), 'Low', 2, 'O(T n²)', 'High', 'Discrete'),
            'predecon': ('Density', 2004, (True, False, False, False, True, True, True), 'Low', 4, 'O(d n²)', 'High', 'Numerical'),
            'denstream': ('Density', 2006, (True, False, True, True, True, True, False), 'High', 4, 'O(n)', 'Low', 'Numerical'),
            'bang': ('Grid', 1997, (True, True, False, True, True, False, True), 'Low', 2, 'O(n)', 'Low', 'Numerical'),
            'proclus': ('Grid', 1997, (True, True, False, False, True, False, False), 'Low', 2, 'O(n)', 'Low', 'Mixed'),
            'clique': ('Grid', 1998, (True, True, False, True, True, True, True), 'High', 2, 'O(n + k²)', 'Low', 'Numerical'),
            'fcm_pyc': ('Model', 1984, (False, False, False, False, False, False, False), 'Intermediate', 1, 'O(n)', 'Low', 'Numerical'),
            'fuzzy_cmeans': ('Model', 1984, (False, False, False, False, False, False, False), 'Intermediate', 1, 'O(n)', 'Low', 'Numerical'),
            'som_pyc': ('Model', 1999, (False, True, False, False, False, True, False), 'Low', 3, 'O(n² m)', 'High', 'Numerical'),
            'gaussian_mixture_sk': ('Model', 2000, (False, False, False, False, True, True, False), 'Low', 0, 'O(k t n²)', 'High', 'Numerical'),
            'kmeans_sk': ('Partitioning', 1967, (False, False, False, False, False, False, False), 'High', 2, 'O(n k d t)', 'Intermediate', 'Numerical'),
            'clarans': ('Partitioning', 2002, (True, False, False, True, True, True, True), 'Intermediate', 2, 'O(n² k)', 'High', 'Numerical'),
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
        # Sources and implementation caveats: docs/algorithm_metadata_sources.md.
        # Flags: large, high-dimensional, streaming, spatial, noise, shape, order.
        expected = {
            'agglomerative_sk': ('Hierarchical', 1963, (False, False, False, False, False, False, True), 'Intermediate', 2, 'O(n²)', 'High', 'Numerical'),
            'balltree': ('Hierarchical', 1989, (False, False, False, False, False, False, True), 'Low', 2, 'O(n² d)', 'High', 'Numerical'),
            'hdbscan_sk': ('Density', 2013, (True, False, False, True, True, True, True), 'Intermediate', 3, 'O(n log n)', 'Intermediate', 'Numerical'),
            'kmedians_pyc': ('Partitioning', 1988, (False, False, False, False, False, False, False), 'Intermediate', 2, 'O(t (n k d + d n log n))', 'Intermediate', 'Numerical'),
            'mbsas_pyc': ('Partitioning', 2009, (True, False, False, False, False, False, False), 'Intermediate', 2, 'O(n k d)', 'Intermediate', 'Numerical'),
            'minibatchkmeans_sk': ('Partitioning', 2010, (True, False, True, False, False, False, False), 'High', 2, 'O(t b k d)', 'Intermediate', 'Numerical'),
            'spectral_biclustering_sk': ('Model', 2003, (False, True, False, False, False, False, False), 'Low', 2, 'O(n d min(n, d))', 'High', 'Numerical'),
            'vptree_bregman': ('Hierarchical', 1991, (False, False, False, False, False, False, True), 'Low', 2, 'O(n² d)', 'High', 'Numerical'),
            'waveclustering': ('Grid', 1998, (True, False, False, True, True, True, True), 'Intermediate', 2, 'O(n d + g^d)', 'Low', 'Numerical'),
            'xmeans_pyc': ('Partitioning', 2000, (True, False, False, False, False, False, False), 'High', 3, 'O(s t n k d)', 'Intermediate', 'Numerical'),
            'robust_single_linkage': ('Hierarchical', 2010, (False, False, False, True, True, True, True), 'Low', 4, 'O(n²)', 'High', 'Numerical'),
        }
        boolean_fields = ('large_dataset', 'high_dimensional', 'stream_data', 'spatial_data',
                          'handling_noise', 'arbitrary_shape', 'sequence_independent')
        for strategy_id, values in expected.items():
            with self.subTest(strategy_id=strategy_id):
                features = AlgorithmStrategiesManager.get_description(strategy_id).features
                actual = (features.category, features.publication_year,
                          tuple(getattr(features, field) for field in boolean_fields),
                          features.scalability, features.parameters, features.time_complexity,
                          features.time_complexity_class, features.data_type)
                self.assertEqual(actual, values)

    def test_every_registered_feature_cell_is_populated(self):
        from dataclasses import fields
        for strategy_id, strategy in AlgorithmStrategiesManager.available().items():
            for field in fields(strategy.description.features):
                with self.subTest(strategy_id=strategy_id, field=field.name):
                    value = getattr(strategy.description.features, field.name)
                    self.assertIsNotNone(value)
                    self.assertNotEqual(value, '')

    def test_complexity_symbols_on_matching_controls(self):
        mappings = {
            'clarans': {'number_clusters': 'k'},
            'gaussian_mixture_sk': {'n_components': 'k', 'max_iter': 't'},
            'kmeans_sk': {'n_clusters': 'k', 'max_iter': 't', 'n_components': 'd'},
            'kmedians_pyc': {'n_clusters': 'k', 'itermax': 't'},
            'mbsas_pyc': {'maximum_clusters': 'k'},
            'meanshift_sk': {'max_iter': 'T'},
            'minibatchkmeans_sk': {'n_clusters': 'k', 'max_iter': 't', 'batch_size': 'b', 'n_components': 'd'},
            'waveclustering': {'n_grid': 'g'},
            'xmeans_pyc': {'kmax': 'k'},
        }
        for strategy_id, params in mappings.items():
            for key, symbol in params.items():
                with self.subTest(strategy_id=strategy_id, parameter=key):
                    name = AlgorithmStrategiesManager.get_params(strategy_id)[key].name
                    self.assertTrue(name.endswith(f' ({symbol})'), name)
        # An unrelated neighbor count is not the cluster-count k in a formula.
        self.assertFalse(AlgorithmStrategiesManager.get_params('balltree')['n_neighbors'].name.endswith(' (k)'))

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
