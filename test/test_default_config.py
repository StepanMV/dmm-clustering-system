"""First-run configuration seeding checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import src.algorithms
import src.generation
from src.core.algorithm_strategy_manager import AlgorithmStrategiesManager
from src.core.config_manager import ConfigManager, SavedConfig
from src.core.default_config import load_startup_config
from src.core.generation_strategy_manager import GenerationStrategiesManager


ROOT = Path(__file__).resolve().parents[1]
BUNDLED_DEFAULT = ROOT / 'resources' / 'default_config.json'


class DefaultConfigTests(unittest.TestCase):
    def _load_startup_config(self, path: Path) -> ConfigManager:
        with patch('src.core.default_config._read_bundled_default', return_value=BUNDLED_DEFAULT.read_bytes()):
            return load_startup_config(path)

    def test_missing_file_is_seeded_with_registry_defaults(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'configs.json'
            manager = self._load_startup_config(path)

            self.assertTrue(path.is_file())
            stored_algorithms = {config.definition_id: config for config in manager.list('algorithm')}
            for definition_id in AlgorithmStrategiesManager.available():
                with self.subTest(definition_id=definition_id):
                    self.assertIn(definition_id, stored_algorithms)
                    self.assertEqual(stored_algorithms[definition_id].parameters,
                                     AlgorithmStrategiesManager.create_config(definition_id).parameters)

            stored_datasets = {config.definition_id: config for config in manager.list('dataset')}
            self.assertEqual(set(stored_datasets), {'make_blobs', 'make_moons', 'make_spheres', 'make_dna'})
            for definition_id, config in stored_datasets.items():
                with self.subTest(definition_id=definition_id):
                    self.assertEqual(config.parameters, GenerationStrategiesManager.create_config(definition_id).parameters)

    def test_embedded_resource_seeds_expected_configuration_inventory(self):
        with TemporaryDirectory() as directory:
            manager = load_startup_config(Path(directory) / 'configs.json')

        self.assertEqual(len(manager.list('algorithm')), 32)
        self.assertEqual({config.definition_id for config in manager.list('dataset')},
                         {'make_blobs', 'make_moons', 'make_spheres', 'make_dna'})

    def test_existing_empty_file_is_not_reseeded(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'configs.json'
            path.write_text(json.dumps({'version': ConfigManager.VERSION, 'configs': []}), encoding='utf-8')

            with patch('src.core.default_config._read_bundled_default', side_effect=AssertionError('must not seed')):
                manager = load_startup_config(path)

            self.assertEqual(manager.list(), [])
            self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['configs'], [])

    def test_existing_unavailable_algorithm_is_preserved(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'configs.json'
            original = ConfigManager()
            original.add(SavedConfig('algorithm', 'future_or_unavailable', 'Unavailable', {'option': 1}, id='saved'))
            original.save(path)

            with patch('src.core.default_config._read_bundled_default', side_effect=AssertionError('must not seed')):
                loaded = load_startup_config(path)

            self.assertEqual(loaded.get('saved').definition_id, 'future_or_unavailable')
            self.assertEqual(loaded.get('saved').parameters, {'option': 1})


if __name__ == '__main__':
    unittest.main()
