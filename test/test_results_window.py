"""Results-run lifecycle integration with a controllable Qt worker."""
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton
from src.ui.main_window.main_window import MainWindow
from src.util.config_manager import ConfigManager
from src.util.algorithm_strategy_manager import AlgorithmStrategiesManager
from src.util.generation_strategy_manager import GenerationStrategiesManager


class FakeWorker(QObject):
    resultReady = Signal(object)
    progressChanged = Signal(int, int)
    finished = Signal()

    def __init__(self, datasets, algorithms):
        super().__init__()
        self.datasets = datasets
        self.algorithms = algorithms
        self.started = False
        self.cancelled = False

    def start(self):
        self.started = True

    def request_cancel(self):
        self.cancelled = True


class ResultsWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.manager = ConfigManager()
        for name, enabled in [('included', True), ('excluded', False)]:
            config = GenerationStrategiesManager.create_config('make_blobs')
            config.name = name
            saved = self.manager.add_generation(config)
            if not enabled:
                saved.enabled = False
                self.manager.update(saved)
        algorithm = AlgorithmStrategiesManager.create_config('kmeans_sk')
        algorithm.name = 'KMeans'
        self.manager.add_strategy(algorithm)
        self.window = MainWindow(self.manager, Path(self.temp.name) / 'configs.json')
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        if self.window._results_worker is not None:
            self.window._results_worker.finished.emit()
        self.window.close()
        self.app.processEvents()
        self.temp.cleanup()

    def test_log_console_and_progress_bar(self):
        import logging
        self.assertIn('Registered algorithm:', self.window.log_console.toPlainText())
        logging.getLogger('clustsystem.test').warning('console test event')
        self.app.processEvents()
        self.assertIn('console test event', self.window.log_console.toPlainText())
        self.assertEqual(self.window.progress_bar.minimumWidth(), 160)
        self.assertEqual(self.window.progress_bar.maximumWidth(), 160)
        self.window.findChild(QPushButton, 'clearLogsButton').click()
        self.assertEqual(self.window.log_console.toPlainText(), '')

    def test_background_thread_log_reaches_console(self):
        import logging
        import threading
        thread = threading.Thread(target=lambda: logging.getLogger('clustsystem.test').info('background event'))
        thread.start()
        thread.join()
        self.app.processEvents()
        self.assertIn('background event', self.window.log_console.toPlainText())

    @patch('src.ui.main_window.main_window.ResultsWorker', FakeWorker)
    def test_run_results_and_errors_are_logged(self):
        from types import SimpleNamespace
        self.window.run_results()
        self.window._results_worker.resultReady.emit(SimpleNamespace(
            dataset_name='Broken dataset', algorithm_name='Algorithm', error='MemoryError',
            dataset_id='d', algorithm_id='a', points=None, labels=None, accuracy=None, image_shape=None))
        self.app.processEvents()
        text = self.window.log_console.toPlainText()
        self.assertIn('Starting clustering', text)
        self.assertIn('Clustering failed for Broken dataset / Algorithm: MemoryError', text)

    @patch('src.ui.main_window.main_window.ResultsWorker', FakeWorker)
    def test_run_progress_busy_and_close(self):
        self.window.run_results()
        worker = self.window._results_worker
        self.assertTrue(worker.started)
        self.assertEqual([c.name for c in worker.datasets], ['included'])
        self.assertEqual(len(worker.algorithms), 1)
        self.assertFalse(self.window.dataset_cards.isEnabled())
        self.assertFalse(self.window.algorithm_cards.isEnabled())
        self.window.run_results()
        self.assertIs(worker, self.window._results_worker)
        old = self.manager.list('dataset')
        self.window.set_dataset_enabled(old[0].id, False)
        self.assertEqual(old, self.manager.list('dataset'))
        worker.progressChanged.emit(1, 1)
        self.assertEqual(self.window.progress_bar.value(), 1)
        self.window.close()
        self.assertTrue(worker.cancelled)
        self.assertTrue(self.window.isVisible())
        worker.finished.emit()
        self.app.processEvents()
        self.assertFalse(self.window.isVisible())
        self.assertIsNone(self.window._results_worker)

    @patch('src.ui.main_window.main_window.ResultsWorker', FakeWorker)
    def test_stop_button_requests_cancellation(self):
        self.window.run_results()
        worker = self.window._results_worker
        self.window.results_page.run_button.click()
        self.assertTrue(worker.cancelled)
        self.assertEqual(self.window.results_page.run_button.text(), 'Cancelling...')

    def test_real_run_and_regroup(self):
        import time
        from PySide6.QtWidgets import QTabWidget
        self.window.findChild(QTabWidget, 'tabWidget').setCurrentIndex(3)
        self.window.results_page.run_button.click()
        deadline = time.monotonic() + 90
        while self.window._results_worker is not None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.02)
        self.app.processEvents()
        self.assertIsNone(self.window._results_worker, 'real run did not finish')
        self.assertEqual(self.window.progress_bar.value(), 1)
        self.assertEqual(len(self.window.results_page._records), 1)
        record = self.window.results_page._records[0]
        self.assertIsNone(record.error)
        self.assertIsNotNone(record.accuracy)
        self.window.results_page.group_by_algorithm.setChecked(True)
        self.app.processEvents()
        self.assertEqual(len(self.window.results_page._records), 1)

    @patch('src.ui.main_window.main_window.QMessageBox.information')
    def test_empty_selection_is_explained(self, information):
        for config in self.manager.enabled('algorithm'):
            config.enabled = False
            self.manager.update(config)
        self.window.run_results()
        information.assert_called_once()
        self.assertIsNone(self.window._results_worker)


if __name__ == '__main__':
    unittest.main()
