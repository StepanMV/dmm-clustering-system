"""Offscreen tests for algorithm cards and main-window integration."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication, QDialog, QLabel

from src.ui.main_window.main_window import MainWindow
from src.util.config_manager import ConfigManager, SavedConfig
from src.util.strategy_manager import StrategyConfig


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
        self.assertIn('unavailable', cards.cards[0].findChild(QLabel, 'algorithmName').text())

    @patch('src.ui.main_window.main_window.AlgorithmSelection')
    def test_add_saves_and_cancel_does_not(self, dialog_class):
        dialog = dialog_class.return_value
        dialog.exec.return_value = QDialog.DialogCode.Rejected
        self.window.algorithm_cards.add_button.click()
        self.assertFalse(self.path.exists())
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.selected_config.return_value = StrategyConfig('kmeans_sk', {'n_clusters': 4}, 'New config')
        self.window.algorithm_cards.add_button.click()
        self.assertEqual(len(self.window.algorithm_cards.cards), 7)
        self.assertIn('New config', ConfigManager.load(self.path).names('algorithm'))
        self.assertIn('Config 0', dialog_class.call_args.kwargs['existing_names'])

    @patch('src.ui.main_window.main_window.QMessageBox.critical')
    @patch('src.ui.main_window.main_window.AlgorithmSelection')
    def test_failed_save_rolls_back(self, dialog_class, critical):
        dialog = dialog_class.return_value
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.selected_config.return_value = StrategyConfig('kmeans_sk', {}, 'Not saved')
        with patch.object(self.manager, 'save', side_effect=OSError('failed')):
            self.window.algorithm_cards.add_button.click()
        self.assertNotIn('Not saved', self.manager.names())
        self.assertEqual(len(self.window.algorithm_cards.cards), 6)
        critical.assert_called_once()


if __name__ == '__main__':
    unittest.main()
