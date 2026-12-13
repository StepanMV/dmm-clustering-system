import logging
from pathlib import Path

from PySide6.QtCore import QFile, QIODevice
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QMainWindow, QMessageBox, QProgressBar, QWidget

from src.ui.info.info_page import InfoPage
from src.ui.algorithms.algorithm_controller import AlgorithmController
from src.ui.datasets.dataset_controller import DatasetController
from src.ui.logs.log_console_controller import LogConsoleController
from src.widgets.configuration_cards.configuration_cards import ConfigurationCards
from src.ui.results.results_page import ResultsPage
from src.ui.results.results_worker import ResultsWorker


class MainWindow(QMainWindow):
    def __init__(self, manager, config_path, parent=None):
        super().__init__(parent)
        self.manager = manager
        self.config_path = Path(config_path)
        form_file = QFile(str(Path(__file__).with_suffix('.ui')))
        if not form_file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError(f'Не удалось открыть форму главного окна: {form_file.errorString()}')
        try:
            form = QUiLoader().load(form_file)
        finally:
            form_file.close()
        if form is None:
            raise RuntimeError('Не удалось загрузить форму главного окна')
        self.resize(form.size())
        self.setWindowTitle('ClustSystem')
        self.setCentralWidget(form.takeCentralWidget())
        form.deleteLater()
        tab = self.findChild(QWidget, 'info_tab')
        self.info_page = InfoPage(tab)
        tab.layout().addWidget(self.info_page)
        self.info_page.navigateRequested.connect(self._info_navigate)
        tab = self.findChild(QWidget, 'algorithms_tab')
        self.algorithm_cards = ConfigurationCards(tab)
        tab.layout().addWidget(self.algorithm_cards)
        self.algorithm_controller = AlgorithmController(self, self.algorithm_cards)
        generation_tab = self.findChild(QWidget, 'generation_tab')
        self.dataset_controller = DatasetController(self, generation_tab)
        self.dataset_cards = self.dataset_controller.cards
        generation_tab.layout().addWidget(self.dataset_cards)
        self.logs = LogConsoleController(self)
        self.log_console = self.logs.console
        self._results_worker = None
        self._close_after_run = False
        self._run_cancel_requested = False
        results_tab = self.findChild(QWidget, 'results_tab')
        self.results_page = ResultsPage(results_tab)
        results_tab.layout().addWidget(self.results_page)
        self.results_page.runRequested.connect(self.run_results)
        self.results_page.stopRequested.connect(self.cancel_results)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setObjectName('results_progress')
        self.progress_bar.setFormat(' %v / %m ')
        self.progress_bar.setFixedWidth(160)
        self.progress_bar.hide()
        self.statusBar().addPermanentWidget(self.progress_bar)

    def _info_navigate(self, destination: str):
        if destination.startswith('page/'):
            self.info_page.open_page(destination.removeprefix('page/'))
            return
        tabs = {
            'datasets': 'generation_tab',
            'algorithms': 'algorithms_tab',
            'results': 'results_tab',
            'logs': 'logs_tab',
        }
        tab_name = destination.removeprefix('tab/')
        widget_name = tabs.get(tab_name)
        if widget_name is None:
            return
        widget = self.findChild(QWidget, widget_name)
        tab_widget = self.findChild(QWidget, 'tab_widget')
        if widget is not None and tab_widget is not None:
            tab_widget.setCurrentWidget(widget)

    def run_results(self):
        if self._results_worker is not None:
            return
        datasets = self.manager.enabled('dataset')
        algorithms = self.manager.enabled('algorithm')
        if not datasets or not algorithms:
            QMessageBox.information(self, 'Нечего запускать',
                                    'Включите хотя бы один набор данных и один алгоритм.')
            return
        self._run_cancel_requested = False
        self.statusBar().showMessage('Подготовка наборов данных...')
        logging.getLogger('clustsystem.run').info('Запуск кластеризации: наборов данных - %d, алгоритмов - %d', len(datasets), len(algorithms))
        self.results_page.clear_results()
        self.results_page.set_run_order(datasets, algorithms)
        self.results_page.set_running(True)
        self.algorithm_cards.setEnabled(False)
        self.dataset_cards.setEnabled(False)
        self.progress_bar.setRange(0, len(datasets))
        self.progress_bar.setValue(0)
        self.progress_bar.show()
        worker = ResultsWorker(datasets, algorithms)
        self._results_worker = worker
        worker.resultReady.connect(self._results_received)
        worker.progressChanged.connect(self._results_progress)
        if hasattr(worker, 'preparationProgress'):
            worker.preparationProgress.connect(self._preparation_progress)
        worker.finished.connect(self._results_finished)
        worker.start()

    def _results_received(self, result):
        logger = logging.getLogger('clustsystem.run')
        if result.error:
            logger.error('Ошибка кластеризации для %s / %s: %s', result.dataset_name, result.algorithm_name, result.error)
        else:
            def metric(name, seconds=False):
                value = getattr(result, name, None)
                return 'N/A' if value is None else f'{value:.6g}' + (' с' if seconds else '')
            logger.info(
                'Кластеризация завершена для %s / %s | Время выполнения: %s | Индекс Данна: %s | '
                'Средний индекс Данна: %s | Индекс Дэвиса - Болдина: %s',
                result.dataset_name, result.algorithm_name, metric('run_time', True),
                metric('dunn_index'), metric('dunn_index_mean'), metric('davies_bouldin_index'))
        self.results_page.add_result(result)

    def _preparation_progress(self, completed, total, name):
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(completed)
        self.progress_bar.setToolTip(f'Подготовка набора данных: {name}')

    def _results_progress(self, completed, total):
        self.progress_bar.setToolTip('Кластеризация пар «набор данных - алгоритм»')
        if not self._run_cancel_requested:
            self.statusBar().showMessage('Проведение кластеризации...')
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(completed)

    def cancel_results(self):
        worker = self._results_worker
        if worker is None:
            return
        self._run_cancel_requested = True
        logging.getLogger('clustsystem.run').info('Запрошена отмена')
        worker.request_cancel()
        self.results_page.set_running(True, cancelling=True)
        self.statusBar().showMessage('Отмена кластеризации...')

    def _results_finished(self):
        worker = self.sender() or self._results_worker
        if worker is not self._results_worker:
            # A late signal from a force-stopped worker must not reset a newer run.
            if worker is not None:
                worker.deleteLater()
            return
        outcome = 'Кластеризация отменена' if self._run_cancel_requested else 'Кластеризация завершена'
        logging.getLogger('clustsystem.run').info(outcome)
        self.statusBar().showMessage(outcome, 5000)
        self._run_cancel_requested = False
        self._results_worker = None
        self.results_page.set_running(False)
        self.algorithm_cards.setEnabled(True)
        self.dataset_cards.setEnabled(True)
        if worker is not None:
            worker.deleteLater()
        if self._close_after_run:
            self._close_after_run = False
            self.close()

    def closeEvent(self, event):
        if self._results_worker is not None:
            self._close_after_run = True
            self.cancel_results()
            self.statusBar().showMessage('Завершение кластеризации перед закрытием...')
            event.ignore()
            return
        super().closeEvent(event)
