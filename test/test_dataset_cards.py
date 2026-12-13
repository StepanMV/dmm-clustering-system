"""Dataset cards and generation tab integration."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication, QDialog, QTabWidget
from src.ui.main_window.main_window import MainWindow
from src.core.config_manager import ConfigManager, SavedConfig
from src.core.generation_strategy_manager import GenerationStrategiesManager
from src.widgets.square_graphics_view.square_graphics_view import SquareGraphicsView
from src.widgets.interactive_preview.interactive_preview import InteractivePreview


class DatasetCardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.directory = TemporaryDirectory()
        self.path = Path(self.directory.name) / 'configs.json'
        self.manager = ConfigManager()
        self.window = MainWindow(self.manager, self.path)
        self.window.findChild(QTabWidget, 'tab_widget').setCurrentIndex(1)
        self.window.resize(1000, 700)
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.window.close()
        self.app.processEvents()
        self.directory.cleanup()

    @patch('src.ui.datasets.dataset_controller.GeneratorSelection')
    def test_add_edit_disable_delete_and_reload(self, dialog_type):
        dialog = dialog_type.return_value
        dialog.exec.return_value = QDialog.DialogCode.Rejected
        self.window.dataset_cards.add_button.click()
        self.assertFalse(self.path.exists())
        config = GenerationStrategiesManager.create_config('make_blobs')
        config.name = 'Набор данных'
        dialog.selected_config.return_value = config
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        self.window.dataset_cards.add_button.click()
        card = self.window.dataset_cards.cards[0]
        self.assertIsInstance(card.picture, SquareGraphicsView)
        self.assertFalse(card.picture.isHidden())
        for _ in range(4):
            self.app.processEvents()
        self.assertIsInstance(card.picture, InteractivePreview)
        config_id = card.config_id
        config.name = 'Edited'
        card.edit_button.click()
        self.assertEqual(self.manager.get(config_id).name, 'Edited')
        self.assertEqual(dialog_type.call_args.kwargs['initial_config'].name, 'Набор данных')
        self.window.dataset_cards.cards[0].disable_button.click()
        self.assertFalse(ConfigManager.load(self.path).get(config_id).enabled)
        self.window.dataset_cards.cards[0].delete_button.click()
        self.assertEqual(ConfigManager.load(self.path).list('dataset'), [])

    @patch('src.ui.datasets.dataset_controller.QMessageBox.critical')
    @patch('src.ui.datasets.dataset_controller.GeneratorSelection')
    def test_failed_add_and_toggle_roll_back(self, dialog_type, critical):
        config = GenerationStrategiesManager.create_config('make_blobs')
        config.name = 'Набор данных'
        dialog_type.return_value.exec.return_value = QDialog.DialogCode.Accepted
        dialog_type.return_value.selected_config.return_value = config
        with patch.object(self.manager, 'save', side_effect=OSError('failed')):
            self.window.dataset_cards.add_button.click()
        self.assertEqual(self.manager.list('dataset'), [])
        saved = self.manager.add_generation(config)
        self.window.dataset_controller.refresh_datasets()
        with patch.object(self.manager, 'save', side_effect=OSError('failed')):
            self.window.dataset_cards.cards[0].disable_button.click()
        self.assertTrue(self.manager.get(saved.id).enabled)
        self.assertEqual(critical.call_count, 2)

    def test_dataset_thumbnail_is_prominent_and_controls_hidden(self):
        config = GenerationStrategiesManager.create_config('make_dna')
        config.name = 'DNA'
        self.manager.add_generation(config)
        self.window.dataset_controller.refresh_datasets()
        for _ in range(4):
            self.app.processEvents()
        card = self.window.dataset_cards.cards[0]
        self.assertGreaterEqual(card.picture.view.width(), 180)
        self.assertEqual(card.picture.view.width(), card.picture.view.height())
        self.assertIsInstance(card.picture, InteractivePreview)
        self.assertFalse(card.picture.save_button.isHidden())
        self.assertFalse(card.picture.copy_button.isHidden())
        self.assertGreater(self.window.dataset_cards.min_card_width,
                           self.window.algorithm_cards.min_card_width)

    def test_unavailable_generator_kept(self):
        self.manager.add(SavedConfig('dataset', 'missing', 'Saved', {}))
        self.window.dataset_controller.refresh_datasets()
        card = self.window.dataset_cards.cards[0]
        self.assertIn('недоступно', card.definition_label.toolTip())
        for _ in range(4):
            self.app.processEvents()
        self.assertTrue(card._preview_attempted)
        self.assertIn('Предпросмотр недоступен', card.picture.toolTip())
        with patch('src.ui.datasets.dataset_controller.QMessageBox.warning') as warning:
            card.edit_button.click()
        warning.assert_called_once()


if __name__ == '__main__':
    unittest.main()
