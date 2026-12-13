"""Visibility-driven interactive dataset card previews."""
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication, QTabWidget
from src.ui.main_window.main_window import MainWindow
from src.ui.generator_selection.preview import PREVIEW_SAMPLE_LIMIT
from src.core.config_manager import ConfigManager, SavedConfig
from src.core.generation_strategy_manager import GenerationStrategiesManager as Manager
from src.widgets.interactive_preview.interactive_preview import InteractivePreview


class LazyPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.manager = ConfigManager()
        for i in range(8):
            config = Manager.create_config('make_blobs')
            config.name = f'Dataset {i}'
            self.manager.add_generation(config)
        self.window = MainWindow(self.manager, Path(self.temp.name) / 'config.json')
        self.window.resize(400, 550)

    def tearDown(self):
        self.window.close()
        self.app.processEvents()
        self.temp.cleanup()

    def pump(self):
        for _ in range(4):
            self.app.processEvents()

    def test_hidden_scroll_and_refresh(self):
        cards = self.window.dataset_cards
        with patch.object(self.window.dataset_cards, 'preview_factory', wraps=self.window.dataset_controller._dataset_result) as generate:
            self.window.show()
            self.pump()
            self.assertEqual(generate.call_count, 0)
            self.window.findChild(QTabWidget, 'tab_widget').setCurrentIndex(1)
            self.pump()
            self.assertIsInstance(cards.cards[0].picture, InteractivePreview)
            self.assertLess(generate.call_count, len(cards.cards))
            first = cards.cards[0].picture
            bar = cards.scroll.verticalScrollBar()
            bar.setValue(bar.maximum())
            self.pump()
            self.assertIsInstance(cards.cards[-1].picture, InteractivePreview)
            bar.setValue(0)
            self.pump()
            self.assertIs(cards.cards[0].picture, first)
            old = cards.cards[0]
            self.window.dataset_controller.refresh_datasets()
            self.pump()
            self.assertIsNot(cards.cards[0], old)

    def test_lazy_preview_fills_card_after_narrow_and_wide_resizes(self):
        self.window.show()
        self.window.findChild(QTabWidget, 'tab_widget').setCurrentIndex(1)
        self.pump()
        for width in (850, 420, 1100, 380):
            self.window.resize(width, 800)
            self.pump()
            card = self.window.dataset_cards.cards[0]
            self.assertIsInstance(card.picture, InteractivePreview)
            host = card.preview_host
            self.assertEqual(host.height(), host.width())
            self.assertEqual(card.picture.size(), host.contentsRect().size())
            self.assertEqual(card.picture.view.width(), card.picture.width())

    def test_failure_is_not_retried(self):
        self.manager.add(SavedConfig('dataset', 'not-installed', 'Missing', {}))
        self.window.dataset_controller.refresh_datasets()
        card = self.window.dataset_cards.cards[-1]
        with patch.object(self.window.dataset_cards, 'preview_factory', wraps=self.window.dataset_controller._dataset_result) as generate:
            card.activate_preview()
            card.activate_preview()
            self.assertEqual(generate.call_count, 1)
            self.assertIn('Предпросмотр недоступен', card.picture.toolTip())

    def test_sample_limit_does_not_mutate_config(self):
        config = self.manager.list('dataset')[0]
        config.parameters['n_samples'] = PREVIEW_SAMPLE_LIMIT + 5
        result = self.window.dataset_controller._dataset_result(config)
        self.assertEqual(len(result.points), PREVIEW_SAMPLE_LIMIT)
        self.assertEqual(config.parameters['n_samples'], PREVIEW_SAMPLE_LIMIT + 5)


if __name__ == '__main__':
    unittest.main()
