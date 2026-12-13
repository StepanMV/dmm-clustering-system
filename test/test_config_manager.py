"""Persistence and isolation checks for saved configurations."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.util.config_manager import ConfigManager, SavedConfig
from src.util.algorithm_strategy_manager import AlgorithmStrategyConfig


class ConfigManagerTests(unittest.TestCase):
    def test_round_trip_multiple_configs_and_special_values(self):
        manager = ConfigManager()
        first = manager.add_strategy(AlgorithmStrategyConfig('unknown_algorithm', {'limit': math.inf, 'lower': -math.inf,
                                      'nested': [{'$float': 'literal', '$dict': [1]}]}, 'Trial'))
        second = manager.add_strategy(AlgorithmStrategyConfig('unknown_algorithm', {'limit': 5}, 'Trial'))
        manager.add(SavedConfig('dataset', 'future_generator', 'Data', {'offset': [0, 1]}))
        self.assertNotEqual(first.id, second.id)
        first.parameters['limit'] = 10
        self.assertEqual(manager.get(first.id).parameters['limit'], math.inf)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'configs.json'
            manager.save(path)
            document = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(document['version'], ConfigManager.VERSION)
            loaded = ConfigManager.load(path)
            self.assertEqual(loaded.get(first.id).parameters['nested'], [{'$float': 'literal', '$dict': [1]}])
            self.assertEqual(loaded.get(first.id).parameters['lower'], -math.inf)
            executable = loaded.get(second.id).to_strategy()
            executable.parameters['limit'] = 99
            self.assertEqual(loaded.get(second.id).parameters['limit'], 5)
            self.assertEqual(len(loaded.list('algorithm')), 2)
            self.assertEqual(loaded.names('dataset'), {'Data'})
            updated = loaded.get(second.id)
            updated.name = 'Renamed'
            loaded.update(updated)
            loaded.remove(first.id)
            loaded.save(path)
            self.assertEqual(ConfigManager.load(path).get(second.id).name, 'Renamed')

    def test_invalid_data_does_not_replace_existing_file(self):
        manager = ConfigManager()
        with self.assertRaises(ValueError):
            manager.add(SavedConfig('algorithm', 'test', 'bad', {'value': math.nan}))
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'configs.json'
            path.write_text('{"version": 999, "configs": []}', encoding='utf-8')
            with self.assertRaises(ValueError):
                ConfigManager.load(path)
            self.assertEqual(json.loads(path.read_text())['version'], 999)
            path.write_text('{"version": 1, "configs": [', encoding='utf-8')
            with self.assertRaises(ValueError):
                ConfigManager.load(path)

    def test_version_one_migrates_enabled_by_default(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'configs.json'
            path.write_text(json.dumps({'version': 1, 'configs': [{
                'id': 'old', 'kind': 'algorithm', 'definition_id': 'x',
                'name': 'Old', 'parameters': {}}]}), encoding='utf-8')
            manager = ConfigManager.load(path)
            self.assertTrue(manager.get('old').enabled)
            manager.save(path)
            self.assertTrue(ConfigManager.load(path).get('old').enabled)

    def test_duplicate_ids_rejected(self):
        manager = ConfigManager()
        config = SavedConfig('algorithm', 'id', 'name', {})
        manager.add(config)
        with self.assertRaises(ValueError):
            manager.add(config)


if __name__ == '__main__':
    unittest.main()
