"""Registry and dataset shape checks for generation strategies."""
import unittest
import numpy as np
import src.generation
from src.util.generation_strategy_manager import GenerationResult, GenerationStrategiesManager as Manager


class GenerationStrategyTests(unittest.TestCase):
    def test_registered_defaults_produce_aligned_datasets(self):
        expected = {'make_blobs': (100, 2), 'make_circles': (100, 2),
                    'make_moons': (100, 2), 'make_dna': (600, 3),
                    'make_spheres': (100, 3)}
        self.assertEqual(set(Manager.available()), set(expected))
        for strategy_id, shape in expected.items():
            with self.subTest(strategy_id=strategy_id):
                result = Manager.create(strategy_id).generate(Manager.create_config(strategy_id).parameters)
                self.assertEqual(result.points.shape, shape)
                self.assertEqual(result.labels.shape, (shape[0],))
                self.assertEqual(Manager.get_description(strategy_id).dimensions,
                                 None if strategy_id == 'make_blobs' else shape[1])

    def test_dna_labels_and_guides(self):
        config = Manager.create_config('make_dna')
        config.parameters.update(n_samples=4, center_low=0, center_high=0)
        result = Manager.create('make_dna').generate(config.parameters)
        np.testing.assert_array_equal(result.labels, [0, 0, 0, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(result.points[:4], result.guides[0])
        np.testing.assert_array_equal(result.points[4:], result.guides[1])

    def test_blobs_dimensions_and_seed(self):
        config = Manager.create_config('make_blobs')
        config.parameters['n_features'] = 4
        first = Manager.create('make_blobs').generate(config.parameters)
        second = Manager.create('make_blobs').generate(config.parameters)
        self.assertEqual(first.points.shape, (100, 4))
        np.testing.assert_array_equal(first.points, second.points)
        np.testing.assert_array_equal(first.labels, second.labels)

    def test_result_validation(self):
        with self.assertRaises(ValueError):
            GenerationResult(np.zeros((3, 2)), [1, 2])
        with self.assertRaises(ValueError):
            GenerationResult(np.zeros((3, 2)), guides=(np.zeros((2, 3)),))
        with self.assertRaises(ValueError):
            GenerationResult(np.zeros(3))

    def test_configs_are_independent_and_duplicate_rejected(self):
        first = Manager.create_config('make_blobs')
        first.parameters['n_samples'] = 10
        self.assertEqual(Manager.create_config('make_blobs').parameters['n_samples'], 100)
        with self.assertRaises(ValueError):
            Manager.register('make_blobs')(type('Duplicate', (), {}))

    def test_dataset_config_persistence(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from src.util.config_manager import ConfigManager
        config = Manager.create_config('make_blobs')
        config.name = 'Example'
        manager = ConfigManager()
        saved = manager.add_generation(config)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'configs.json'
            manager.save(path)
            restored = ConfigManager.load(path).get(saved.id).to_generation()
            self.assertEqual(restored, config)
            restored.parameters['n_samples'] = 1
            self.assertEqual(manager.get(saved.id).parameters['n_samples'], 100)

    def test_invalid_dna_offsets(self):
        config = Manager.create_config('make_dna')
        config.parameters.update(center_low=2, center_high=1)
        with self.assertRaises(ValueError):
            Manager.create('make_dna').generate(config.parameters)


if __name__ == '__main__':
    unittest.main()
