"""Results-run lifecycle integration with a controllable Qt worker."""
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton, QToolButton
from src.ui.main_window.main_window import MainWindow
from src.core.config_manager import ConfigManager
from src.core.algorithm_strategy_manager import AlgorithmStrategiesManager
from src.core.generation_strategy_manager import GenerationStrategiesManager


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
        self.assertIn('Зарегистрирован алгоритм:', self.window.log_console.toPlainText())
        logging.getLogger('clustsystem.test').warning('console test event')
        self.app.processEvents()
        self.assertIn('console test event', self.window.log_console.toPlainText())
        self.assertEqual(self.window.progress_bar.minimumWidth(), 160)
        self.assertEqual(self.window.progress_bar.maximumWidth(), 160)
        self.window.progress_bar.show()
        self.app.processEvents()
        self.window.findChild(QToolButton, 'clear_logs_button').click()
        self.assertEqual(self.window.log_console.toPlainText(), '')

    def test_log_action_icons_are_small_squares(self):
        for name in ('clear_logs_button', 'save_logs_button', 'copy_logs_button'):
            button = self.window.findChild(QToolButton, name)
            self.assertIsNotNone(button)
            self.assertEqual(button.width(), button.height())
            self.assertEqual(button.width(), 28)
            self.assertFalse(button.icon().isNull())
            self.assertTrue(button.accessibleName())
            self.assertTrue(button.toolTip())

    def test_severity_fields_are_aligned_and_colored(self):
        import logging
        from PySide6.QtGui import QFontMetricsF, QTextCursor
        console = self.window.log_console
        console.clear()
        logger = logging.getLogger('clustsystem.test')
        for level in (logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL):
            logger.log(level, 'literal <tag> & русский текст')
        self.app.processEvents()
        lines = console.toPlainText().splitlines()
        self.assertEqual(len(lines), 4)
        offsets = [line.index('clustsystem.test:') for line in lines]
        self.assertEqual(len(set(offsets)), 1)
        metrics = QFontMetricsF(console.font())
        widths = [metrics.horizontalAdvance(line[:offset]) for line, offset in zip(lines, offsets)]
        self.assertLess(max(widths) - min(widths), 1.)
        colors = []
        for number, line in enumerate(lines):
            self.assertIn('literal <tag> & русский текст', line)
            cursor = QTextCursor(console.document().findBlockByNumber(number))
            cursor.movePosition(QTextCursor.MoveOperation.Right, QTextCursor.MoveMode.MoveAnchor, 10)
            cursor.movePosition(QTextCursor.MoveOperation.Right, QTextCursor.MoveMode.KeepAnchor, 1)
            colors.append(cursor.charFormat().foreground().color().name())
        self.assertEqual(len(set(colors[:3])), 3)
        self.assertEqual(colors[2], colors[3])

    def test_copy_and_save_export_plain_utf8_logs(self):
        self.window.log_console.clear()
        self.window.logs._append_log('12:34:56  WARNING   test: Пример <tag> & text')
        expected = self.window.log_console.toPlainText()
        self.window.findChild(QToolButton, 'copy_logs_button').click()
        self.assertEqual(self.app.clipboard().text(), expected)
        path = Path(self.temp.name) / 'export.log'
        with patch('src.ui.logs.log_console_controller.QFileDialog.getSaveFileName',
                   return_value=(str(path), '')):
            self.window.findChild(QToolButton, 'save_logs_button').click()
        self.assertEqual(path.read_text(encoding='utf-8'), expected)

    def test_cancelled_save_does_nothing(self):
        with patch('src.ui.logs.log_console_controller.QFileDialog.getSaveFileName', return_value=('', '')), \
                patch('src.ui.logs.log_console_controller.Path.write_text') as write:
            self.window.logs.save_logs()
        write.assert_not_called()

    def test_save_error_is_explained(self):
        with patch('src.ui.logs.log_console_controller.QFileDialog.getSaveFileName',
                   return_value=(str(Path(self.temp.name) / 'missing' / 'export.log'), '')), \
                patch('src.ui.logs.log_console_controller.QMessageBox.warning') as warning:
            self.window.logs.save_logs()
        warning.assert_called_once()
        self.assertIn('Не удалось сохранить журнал', self.window.log_console.toPlainText())

    def test_preparation_progress_and_metrics_are_visible(self):
        from src.core.results_execution import ResultRecord
        self.window._preparation_progress(1, 3, 'Moons')
        self.assertEqual(self.window.progress_bar.maximum(), 3)
        self.assertEqual(self.window.progress_bar.value(), 1)
        self.assertIn('Подготовка', self.window.progress_bar.toolTip())
        self.assertIn('Moons', self.window.progress_bar.toolTip())
        self.window._results_progress(2, 9)
        self.assertEqual(self.window.progress_bar.maximum(), 9)
        self.assertEqual(self.window.progress_bar.value(), 2)
        result = ResultRecord('d', 'Moons', 'a', 'KMeans', run_time=.125,
                              dunn_index=.3, dunn_index_mean=1.2, davies_bouldin_index=.7)
        self.window._results_received(result)
        self.app.processEvents()
        text = self.window.log_console.toPlainText()
        for label in ('Время выполнения: 0.125 с', 'Индекс Данна: 0.3', 'Средний индекс Данна: 1.2',
                      'Индекс Дэвиса — Болдина: 0.7'):
            self.assertIn(label, text)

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
            dataset_name='Broken dataset', algorithm_name='Алгоритм', error='MemoryError',
            dataset_id='d', algorithm_id='a', points=None, labels=None, accuracy=None, image_shape=None))
        self.app.processEvents()
        text = self.window.log_console.toPlainText()
        self.assertIn('Запуск кластеризации', text)
        self.assertIn('Ошибка кластеризации для Broken dataset / Алгоритм: MemoryError', text)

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
        self.window.dataset_controller.set_dataset_enabled(old[0].id, False)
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
        self.assertEqual(self.window.results_page.run_button.text(), 'Отмена...')
        self.assertIn('Отмена', self.window.statusBar().currentMessage())
        worker.finished.emit()
        self.app.processEvents()
        self.assertEqual(self.window.statusBar().currentMessage(), 'Кластеризация отменена')
        self.assertEqual(self.window.results_page.run_button.text(), 'Запустить')
        self.assertTrue(self.window.dataset_cards.isEnabled())
        self.assertTrue(self.window.algorithm_cards.isEnabled())
        self.window.run_results()
        self.assertEqual(self.window.statusBar().currentMessage(), 'Подготовка датасетов...')
        self.window._results_worker.finished.emit()
        self.assertEqual(self.window.statusBar().currentMessage(), 'Кластеризация завершена')

    def test_real_run_and_regroup(self):
        import time
        from PySide6.QtWidgets import QTabWidget
        self.window.findChild(QTabWidget, 'tab_widget').setCurrentIndex(3)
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
