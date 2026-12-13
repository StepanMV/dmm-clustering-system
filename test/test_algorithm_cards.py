"""Offscreen tests for algorithm cards and main-window integration."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QMessageBox

from src.ui.main_window.main_window import MainWindow
from src.core.config_manager import ConfigManager, SavedConfig
from src.core.algorithm_strategy_manager import AlgorithmStrategyConfig


class CardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.path = Path(self.temp.name) / 'configs.json'
        self.manager = ConfigManager()
        for i in range(6):
            self.manager.add(SavedConfig('algorithm', 'missing_algorithm', f'Config {i}', {'n': i}))
        self.window = MainWindow(self.manager, self.path)
        self.window.resize(1000, 600)
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.window.close()
        self.app.processEvents()
        self.temp.cleanup()

    def test_cards_reflow_and_add_is_last(self):
        cards = self.window.algorithm_cards
        self.assertEqual(len(cards.cards), 6)
        wide_columns = cards._columns
        wide_width = cards.cards[0].width()
        self.window.resize(500, 600)
        self.app.processEvents()
        narrow_columns = cards._columns
        self.assertGreater(wide_columns, narrow_columns)
        self.assertGreater(cards.cards[0].width(), 0)
        self.assertGreater(wide_width, 0)
        index = cards.grid.indexOf(cards.add_button)
        row, column, _, _ = cards.grid.getItemPosition(index)
        self.assertEqual((row, column), divmod(len(cards.cards), narrow_columns))
        self.assertIn('unavailable', cards.cards[0].findChild(QLabel, 'strategy_name_label').toolTip())

    @patch('src.ui.algorithms.algorithm_controller.AlgorithmSelection')
    def test_add_saves_and_cancel_does_not(self, dialog_class):
        dialog = dialog_class.return_value
        dialog.exec.return_value = QDialog.DialogCode.Rejected
        self.window.algorithm_cards.add_button.click()
        self.assertFalse(self.path.exists())
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.selected_config.return_value = AlgorithmStrategyConfig('kmeans_sk', {'n_clusters': 4}, 'New config')
        self.window.algorithm_cards.add_button.click()
        self.assertEqual(len(self.window.algorithm_cards.cards), 7)
        self.assertIn('New config', ConfigManager.load(self.path).names('algorithm'))
        self.assertIn('Config 0', dialog_class.call_args.kwargs['existing_names'])

    def test_title_elision_and_parameter_spacing(self):
        config = SavedConfig('algorithm', 'kmeans_sk', 'A very long configuration name ' * 8,
                             {'first': 1, 'second': 2, 'third': 3})
        self.manager.add(config)
        self.window.algorithm_controller.refresh_algorithms()
        self.app.processEvents()
        card = self.window.algorithm_cards.cards[-1]
        name = card.findChild(QLabel, 'config_name_label')
        self.assertEqual(name.toolTip(), config.name)
        self.assertTrue(name.text().endswith('…'))
        self.assertFalse(name.wordWrap())
        labels = {label.text(): label for label in card.findChildren(QLabel)}
        gap1 = labels['second: 2'].y() - labels['first: 1'].y()
        gap2 = labels['third: 3'].y() - labels['second: 2'].y()
        self.assertEqual(gap1, gap2)

    @patch('src.ui.algorithms.algorithm_controller.AlgorithmSelection')
    def test_edit_and_delete_persist(self, dialog_class):
        saved = self.manager.add(SavedConfig('algorithm', 'kmeans_sk', 'Original', {'n_clusters': 3}))
        self.window.algorithm_controller.refresh_algorithms()
        dialog = dialog_class.return_value
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.selected_config.return_value = AlgorithmStrategyConfig('kmeans_sk', {'n_clusters': 9}, 'Edited')
        self.window.algorithm_cards.cards[-1].edit_button.click()
        self.assertEqual(ConfigManager.load(self.path).get(saved.id).name, 'Edited')
        self.assertEqual(self.manager.get(saved.id).parameters['n_clusters'], 9)
        with patch('src.ui.algorithms.algorithm_controller.QMessageBox.question', return_value=QMessageBox.StandardButton.No):
            next(card for card in self.window.algorithm_cards.cards if card.config_id == saved.id).delete_button.click()
        self.assertEqual(self.manager.get(saved.id).name, 'Edited')
        with patch('src.ui.algorithms.algorithm_controller.QMessageBox.question', return_value=QMessageBox.StandardButton.Yes):
            next(card for card in self.window.algorithm_cards.cards if card.config_id == saved.id).delete_button.click()
        self.assertNotIn(saved.id, [item.id for item in ConfigManager.load(self.path).list()])

    def test_disable_persists_and_preserves_button_width(self):
        card = self.window.algorithm_cards.cards[0]
        config_id = card.config_id
        width = card.disable_button.width()
        card.disable_button.click()
        card = self.window.algorithm_cards.cards[0]
        self.app.processEvents()
        self.assertEqual(card.disable_button.text(), 'Enable')
        self.assertEqual(card.disable_button.width(), width)
        self.assertFalse(ConfigManager.load(self.path).get(config_id).enabled)
        self.assertNotIn(config_id, [c.id for c in self.manager.enabled('algorithm')])
        card.disable_button.click()
        self.assertTrue(ConfigManager.load(self.path).get(config_id).enabled)

    @patch('src.ui.algorithms.algorithm_controller.QMessageBox.critical')
    def test_disable_failed_save_rolls_back(self, critical):
        card = self.window.algorithm_cards.cards[0]
        with patch.object(self.manager, 'save', side_effect=OSError('failed')):
            card.disable_button.click()
        self.assertTrue(self.manager.get(card.config_id).enabled)
        self.assertEqual(card.disable_button.text(), 'Disable')
        critical.assert_called_once()

    def test_card_uses_elided_parameters_and_hides_picture(self):
        from src.widgets.elided_label.elided_label import ElidedLabel
        card = self.window.algorithm_cards.cards[0]
        self.assertIsInstance(card.parameters_layout.itemAt(0).widget(), ElidedLabel)
        self.assertTrue(card.picture.isHidden())

    @patch('src.ui.algorithms.algorithm_controller.QMessageBox.critical')
    @patch('src.ui.algorithms.algorithm_controller.AlgorithmSelection')
    def test_failed_save_rolls_back(self, dialog_class, critical):
        dialog = dialog_class.return_value
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.selected_config.return_value = AlgorithmStrategyConfig('kmeans_sk', {}, 'Not saved')
        with patch.object(self.manager, 'save', side_effect=OSError('failed')):
            self.window.algorithm_cards.add_button.click()
        self.assertNotIn('Not saved', self.manager.names())
        self.assertEqual(len(self.window.algorithm_cards.cards), 6)
        critical.assert_called_once()


if __name__ == '__main__':
    unittest.main()
