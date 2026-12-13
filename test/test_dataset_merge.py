"""Merged dataset card and persistence regression tests."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from PySide6.QtWidgets import QApplication
from src.core.config_manager import ConfigManager, SavedConfig
from src.core.generation_strategy_manager import GenerationStrategiesManager as Manager, MERGED_DATASET_ID
from src.ui.main_window.main_window import MainWindow
from src.ui.generator_selection.preview import PALETTE, render_generation_preview


class MergeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.path = Path(self.temp.name) / 'saved.json'
        self.manager = ConfigManager()
        for index, kind in enumerate(('make_moons', 'make_circles', 'normal')):
            config = Manager.create_config(kind)
            config.name = f'Example {index}'
            self.manager.add_generation(config)
        self.original = self.manager.list('dataset')
        self.window = MainWindow(self.manager, self.path)
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.window.close()
        self.app.processEvents()
        self.temp.cleanup()

    def test_merge_repeated_split_and_reload(self):
        cards = self.window.dataset_cards.cards
        cards[0].merge_button.click()
        self.assertEqual(cards[0].merge_button.text(), 'Отмена')
        self.assertEqual(cards[1].merge_button.text(), 'Применить')
        cards[1].merge_button.click()
        records = self.manager.list('dataset')
        merged = next(x for x in records if x.definition_id == MERGED_DATASET_ID)
        self.assertIsNotNone(self.window.dataset_controller._dataset_result(merged))
        result = Manager.create(MERGED_DATASET_ID).generate(merged.parameters)
        self.assertEqual(len(np.unique(result.labels)), 4)
        other = next(x for x in records if x.id != merged.id)
        self.window.dataset_controller.merge_datasets(merged.id, other.id)
        merged = self.manager.list('dataset')[0]
        self.assertEqual(len(merged.parameters['members']), 3)
        self.assertEqual(len(np.unique(Manager.create(MERGED_DATASET_ID).generate(merged.parameters).labels)), 5)
        loaded = ConfigManager.load(self.path).get(merged.id)
        self.assertEqual(loaded.parameters, merged.parameters)
        with patch('src.ui.datasets.dataset_controller.QInputDialog.getText', return_value=('Group', True)):
            self.window.dataset_controller.edit_dataset(merged.id)
        self.assertEqual(self.manager.get(merged.id).name, 'Group')
        self.window.dataset_controller.split_dataset(merged.id)
        restored = self.manager.list('dataset')
        self.assertEqual({c.id for c in restored}, {c.id for c in self.original})
        self.assertEqual({c.id: c for c in restored}, {c.id: c for c in self.original})

    def test_merge_cancel_and_rollback(self):
        cards = self.window.dataset_cards.cards
        cards[0].merge_button.click()
        cards[0].merge_button.click()
        self.assertEqual(cards[1].merge_button.text(), 'Объединить')
        with patch.object(self.manager, 'save', side_effect=OSError('failed')), patch('src.ui.datasets.dataset_controller.QMessageBox.critical'):
            self.window.dataset_controller.merge_datasets(self.original[0].id, self.original[1].id)
        self.assertEqual(self.manager.list('dataset'), self.original)
        self.window.dataset_controller.merge_datasets(self.original[0].id, self.original[1].id)
        merged = next(x for x in self.manager.list('dataset') if x.definition_id == MERGED_DATASET_ID)
        state = deepcopy(self.manager.list('dataset'))
        with patch.object(self.manager, 'save', side_effect=OSError('failed')), patch('src.ui.datasets.dataset_controller.QMessageBox.critical'):
            self.window.dataset_controller.split_dataset(merged.id)
        self.assertEqual(self.manager.list('dataset'), state)

    def test_dimension_mismatch_and_image_controls(self):
        dna = Manager.create_config('make_dna'); dna.name = 'DNA'
        saved = self.manager.add_generation(dna)
        image = self.manager.add(SavedConfig('dataset', 'image', 'Изображение', {}))
        self.window.dataset_controller.refresh_datasets()
        with patch('src.ui.datasets.dataset_controller.QMessageBox.warning') as warning:
            self.window.dataset_controller.merge_datasets(saved.id, self.original[0].id)
        warning.assert_called_once()
        self.assertEqual(len(self.manager.list('dataset')), 5)
        card = next(card for card in self.window.dataset_cards.cards if card.config_id == image.id)
        self.assertTrue(card.merge_button.isHidden())
        self.assertTrue(card.split_button.isHidden())
        self.assertTrue(self.window.algorithm_cards.add_button.isVisibleTo(self.window.algorithm_cards))

    def test_palette_has_ten_distinct_colors(self):
        self.assertGreaterEqual(len(set(PALETTE)), 10)
        config = Manager.create_config('make_blobs')
        config.parameters['centers'] = 10
        result = Manager.create('make_blobs').generate(config.parameters)
        axes = render_generation_preview(result)
        self.assertEqual(len({tuple(c.get_facecolors()[0]) for c in axes.collections}), 10)
