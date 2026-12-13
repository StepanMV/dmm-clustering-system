"""Registry and dataset shape checks for generation strategies."""
import unittest
import numpy as np
import src.generation
from src.util.generation_strategy_manager import GenerationResult, GenerationStrategiesManager as Manager


class GenerationStrategyTests(unittest.TestCase):
    def test_registered_defaults_produce_aligned_datasets(self):
        expected = {'make_blobs': (100, 2), 'make_circles': (100, 2),
                    'make_moons': (100, 2), 'make_dna': (600, 3),
                    'make_spheres': (100, 3), 'normal': (100, 2),
                    'exponential': (100, 2), 'binomial': (100, 2)}
        self.assertEqual(set(Manager.available()), set(expected))
        for strategy_id, shape in expected.items():
            with self.subTest(strategy_id=strategy_id):
                result = Manager.create(strategy_id).generate(Manager.create_config(strategy_id).parameters)
                self.assertEqual(result.points.shape, shape)
                if strategy_id in ('normal', 'exponential', 'binomial'):
                    self.assertIsNone(result.labels)
                else:
                    self.assertEqual(result.labels.shape, (shape[0],))
                self.assertEqual(Manager.get_description(strategy_id).dimensions,
                                 None if strategy_id in ('make_blobs', 'normal', 'exponential', 'binomial') else shape[1])

    def test_dna_labels_and_guides(self):
        config = Manager.create_config('make_dna')
        config.parameters.update(n_samples=4, center_low=0, center_high=0, std=0, noise=0)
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

class GeometryRegressionTests(unittest.TestCase):
    def test_dna_seed_defaults_and_legacy_parameters(self):
        config = Manager.create_config('make_dna').parameters
        first = Manager.create('make_dna').generate(config)
        second = Manager.create('make_dna').generate(config)
        np.testing.assert_array_equal(first.points, second.points)
        self.assertLess(np.std(first.points - np.concatenate(first.guides)), config['width'] / 3)
        np.testing.assert_allclose(first.guides[0][:, :2], -first.guides[1][:, :2])
        legacy = {k: v for k, v in config.items() if k not in ('noise', 'random_state')}
        self.assertEqual(Manager.create('make_dna').generate(legacy).points.shape, first.points.shape)

    def test_spheres_shells_counts_shuffle_and_seed(self):
        from src.generation.make_spheres import make_spheres
        for count in (2, 51, 100):
            points, labels = make_spheres(count, shuffle=False, factor=.4, random_state=7)
            points, labels = np.asarray(points).T, np.asarray(labels)
            self.assertEqual(len(points), count)
            np.testing.assert_allclose(np.linalg.norm(points, axis=1), np.where(labels == 0, 1, .4))
            self.assertTrue(np.all(np.diff(labels) >= 0))
            shuffled, shuffled_labels = make_spheres(count, shuffle=True, factor=.4, random_state=7)
            again, again_labels = make_spheres(count, shuffle=True, factor=.4, random_state=7)
            np.testing.assert_array_equal(shuffled, again)
            np.testing.assert_array_equal(shuffled_labels, again_labels)
            self.assertEqual(sorted(shuffled_labels), sorted(labels.tolist()))


class NoiseMigrationTests(unittest.TestCase):
    def test_background_noise_is_seeded_and_labeled(self):
        for name in ('make_blobs', 'make_moons', 'make_circles', 'make_spheres', 'make_dna'):
            with self.subTest(name=name):
                config = Manager.create_config(name).parameters
                config.update(n_samples=20, noise=.1)
                first = Manager.create(name).generate(config)
                second = Manager.create(name).generate(config)
                np.testing.assert_array_equal(first.points, second.points)
                self.assertEqual(np.count_nonzero(first.labels == -1), round((40 if name == 'make_dna' else 20) * .1))
                self.assertEqual(len(first.points), len(first.labels))

    def test_distribution_background_noise_is_seeded_and_unlabeled(self):
        for name in ('normal', 'exponential', 'binomial'):
            with self.subTest(name=name):
                config = Manager.create_config(name).parameters
                config.update(n_samples=20, noise=.1)
                first = Manager.create(name).generate(config)
                second = Manager.create(name).generate(config)
                np.testing.assert_array_equal(first.points, second.points)
                self.assertEqual(len(first.points), 22)
                self.assertIsNone(first.labels)

    def test_merged_dataset_preserves_noise_labels(self):
        from src.util.generation_strategy_manager import generate_merged_dataset
        members = []
        for name in ('make_moons', 'make_circles'):
            config = Manager.create_config(name).parameters
            config.update(n_samples=20, noise=.1)
            members.append({'definition_id': name, 'parameters': config})
        result = generate_merged_dataset({'members': members})
        self.assertEqual(np.count_nonzero(result.labels == -1), 4)
        self.assertEqual(set(result.labels), {-1, 0, 1, 2, 3})

    def test_legacy_noise_migrates_in_merged_members(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from src.util.config_manager import ConfigManager
        member = {'definition_id': 'make_moons', 'parameters': {'noise': .08}}
        record = {'id': 'a', 'kind': 'dataset', 'definition_id': '__merged_dataset__',
                  'name': 'old', 'parameters': {'members': [member]}, 'enabled': True}
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'old.json'
            path.write_text(json.dumps({'version': 2, 'configs': [record]}), encoding='utf8')
            params = ConfigManager.load(path).get('a').parameters['members'][0]['parameters']
            self.assertEqual(params, {'std': .08, 'noise': 0.0})
