"""Main window integration for saved algorithm configurations."""
import logging
import re
from pathlib import Path
from copy import deepcopy
from dataclasses import asdict

from PySide6.QtCore import QFile, QIODevice, QSize, Slot
from PySide6.QtGui import QColor, QFontDatabase, QIcon, QTextCharFormat, QTextCursor
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QApplication, QToolButton, QDialog, QFileDialog, QInputDialog, QMainWindow, QMessageBox, QProgressBar, QPlainTextEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget

from src.ui.algorithm_selection.algorithm_selection import AlgorithmSelection
from src.ui.main_window.algorithm_cards import AlgorithmCards
from src.ui.main_window.image_dataset import IMAGE_ID, image_pixmap, load_image
from src.ui.main_window.results_page import ResultsPage
from src.util.results_execution import ResultsWorker
from src.util.app_logging import log_buffer
from src.util.config_manager import SavedConfig
from src.ui.generator_selection.generator_selection import GeneratorSelection
from src.ui.generator_selection.preview import PREVIEW_SAMPLE_LIMIT
from src.util.generation_strategy_manager import (GenerationStrategiesManager, MERGED_DATASET_ID,
                                                  generate_merged_dataset)
from src.util.algorithm_strategy_manager import AlgorithmStrategiesManager


class MainWindow(QMainWindow):
    def __init__(self, manager, config_path, parent=None):
        super().__init__(parent)
        self.manager = manager
        self.config_path = Path(config_path)
        form_file = QFile(str(Path(__file__).with_suffix('.ui')))
        if not form_file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError(f'Cannot open main window form: {form_file.errorString()}')
        try:
            form = QUiLoader().load(form_file)
        finally:
            form_file.close()
        if form is None:
            raise RuntimeError('Cannot load main window form')
        self.resize(form.size())
        self.setWindowTitle('ClustSystem')
        self.setCentralWidget(form.takeCentralWidget())
        form.deleteLater()
        tab = self.findChild(QWidget, 'tab_3_algorithms')
        placeholder = tab.findChild(QScrollArea, 'scrollArea')
        self.algorithm_cards = AlgorithmCards(tab)
        tab.layout().replaceWidget(placeholder, self.algorithm_cards)
        placeholder.hide()
        placeholder.deleteLater()
        self.algorithm_cards.addRequested.connect(self.add_algorithm)
        self.algorithm_cards.editRequested.connect(self.edit_algorithm)
        self.algorithm_cards.deleteRequested.connect(self.delete_algorithm)
        self.algorithm_cards.enabledChangeRequested.connect(self.set_algorithm_enabled)
        self.refresh_algorithms()
        self._dataset_previews = {}
        generation_tab = self.findChild(QWidget, 'tab_2_generation')
        generation_layout = generation_tab.layout() or QVBoxLayout(generation_tab)
        generation_layout.setContentsMargins(0, 0, 0, 0)
        self.dataset_cards = AlgorithmCards(generation_tab, registry=GenerationStrategiesManager,
                                            kind='dataset', picture_factory=self._dataset_picture,
                                            preview_factory=self._dataset_result)
        generation_layout.addWidget(self.dataset_cards)
        self.dataset_cards.addRequested.connect(self.add_dataset)
        self.dataset_cards.addImageRequested.connect(self.add_image)
        self.dataset_cards.mergeRequested.connect(self.merge_datasets)
        self.dataset_cards.splitRequested.connect(self.split_dataset)
        self.dataset_cards.editRequested.connect(self.edit_dataset)
        self.dataset_cards.deleteRequested.connect(self.delete_dataset)
        self.dataset_cards.enabledChangeRequested.connect(self.set_dataset_enabled)
        self.refresh_datasets()
        self.log_console = self.findChild(QPlainTextEdit, 'logConsole')
        self.log_console.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        for name, icon, label, action in (
            ('clearLogsButton', 'delete.png', 'Clear logs', self.log_console.clear),
            ('saveLogsButton', 'download.png', 'Save logs to file', self.save_logs),
            ('copyLogsButton', 'copy.png', 'Copy logs to clipboard', self.copy_logs),
        ):
            button = self.findChild(QToolButton, name)
            button.setIcon(QIcon(f':/icons/{icon}'))
            button.setIconSize(QSize(18, 18))
            button.setFixedSize(28, 28)
            # The supplied PNGs have black strokes; keep them legible in dark themes.
            button.setStyleSheet(
                'QToolButton { background: #e8edf2; border: 1px solid #99a3ad; border-radius: 4px; } '
                'QToolButton:hover { background: #dcecff; border-color: #5794d8; } '
                'QToolButton:pressed { background: #accff3; }')
            button.setAccessibleName(label)
            button.clicked.connect(action)
        for message in log_buffer.subscribe(self._append_log):
            self._append_log(message)
        self._results_worker = None
        self._close_after_run = False
        self._run_cancel_requested = False
        results_tab = self.findChild(QWidget, 'tab_4_results')
        self.results_page = ResultsPage(results_tab)
        results_tab.layout().addWidget(self.results_page)
        self.results_page.runRequested.connect(self.run_results)
        self.results_page.stopRequested.connect(self.cancel_results)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setObjectName('resultsProgress')
        self.progress_bar.setFormat(' %v / %m ')
        self.progress_bar.setFixedWidth(160)
        self.progress_bar.hide()
        self.statusBar().addPermanentWidget(self.progress_bar)
        self.progress_spacer = QWidget(self)
        self.progress_spacer.setObjectName('resultsProgressSpacer')
        self.progress_spacer.setFixedWidth(12)
        self.statusBar().addPermanentWidget(self.progress_spacer)

    @Slot(str)
    def _append_log(self, message):
        """Append literal log text, coloring only its fixed-width severity field."""
        console = self.log_console
        scrollbar = console.verticalScrollBar()
        follow = scrollbar.value() >= scrollbar.maximum()
        position = scrollbar.value()
        cursor = QTextCursor(console.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        normal = QTextCharFormat()
        normal.setForeground(console.palette().text())
        dark = console.palette().base().color().lightness() < 128
        colors = ({'INFO': '#70b7ff', 'WARNING': '#ffcd70', 'ERROR': '#ff9292', 'CRITICAL': '#ff9292'}
                  if dark else
                  {'INFO': '#175a9e', 'WARNING': '#8a5700', 'ERROR': '#b42318', 'CRITICAL': '#b42318'})
        match = re.match(r'^\d{2}:\d{2}:\d{2}  (?P<level>[A-Z]+)', message)
        cursor.beginEditBlock()
        if not console.document().isEmpty():
            cursor.insertBlock()
        if match and match['level'] in colors:
            cursor.insertText(message[:match.start('level')], normal)
            severity = QTextCharFormat(normal)
            severity.setForeground(QColor(colors[match['level']]))
            cursor.insertText(match['level'], severity)
            cursor.insertText(message[match.end('level'):], normal)
        else:
            cursor.insertText(message, normal)
        cursor.endEditBlock()
        scrollbar.setValue(scrollbar.maximum() if follow else position)

    def copy_logs(self):
        QApplication.clipboard().setText(self.log_console.toPlainText())

    def save_logs(self):
        filename, _ = QFileDialog.getSaveFileName(
            self, 'Save logs', 'clustering.log', 'Log files (*.log);;Text files (*.txt);;All files (*)')
        if not filename:
            return
        try:
            Path(filename).write_text(self.log_console.toPlainText(), encoding='utf-8')
        except OSError as error:
            logging.getLogger('clustsystem.logs').exception('Could not save logs')
            QMessageBox.warning(self, 'Save logs', f'Could not save logs: {error}')

    def run_results(self):
        if self._results_worker is not None:
            return
        datasets = self.manager.enabled('dataset')
        algorithms = self.manager.enabled('algorithm')
        if not datasets or not algorithms:
            QMessageBox.information(self, 'Nothing to run',
                                    'Enable at least one dataset and one algorithm.')
            return
        self._run_cancel_requested = False
        self.statusBar().showMessage('Clustering in progress...')
        logging.getLogger('clustsystem.run').info('Starting clustering: %d datasets × %d algorithms', len(datasets), len(algorithms))
        self.results_page.clear_results()
        self.results_page.set_running(True)
        self.algorithm_cards.setEnabled(False)
        self.dataset_cards.setEnabled(False)
        self.progress_bar.setRange(0, len(datasets) * len(algorithms))
        self.progress_bar.setValue(0)
        self.progress_bar.show()
        worker = ResultsWorker(datasets, algorithms)
        self._results_worker = worker
        worker.resultReady.connect(self._results_received)
        worker.progressChanged.connect(self._results_progress)
        worker.finished.connect(self._results_finished)
        worker.start()

    def _results_received(self, result):
        logger = logging.getLogger('clustsystem.run')
        if result.error:
            logger.error('Clustering failed for %s / %s: %s', result.dataset_name, result.algorithm_name, result.error)
        else:
            logger.info('Clustering completed for %s / %s', result.dataset_name, result.algorithm_name)
        self.results_page.add_result(result)

    def _results_progress(self, completed, total):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(completed)

    def cancel_results(self):
        """Request cancellation without blocking the GUI event loop."""
        worker = self._results_worker
        if worker is None:
            return
        self._run_cancel_requested = True
        logging.getLogger('clustsystem.run').info('Cancellation requested')
        worker.request_cancel()
        self.results_page.set_running(True, cancelling=True)
        self.statusBar().showMessage('Cancelling the current run...')

    def _results_finished(self):
        worker = self.sender() or self._results_worker
        if worker is not self._results_worker:
            # A late signal from a force-stopped worker must not reset a newer run.
            if worker is not None:
                worker.deleteLater()
            return
        outcome = 'Clustering run cancelled' if self._run_cancel_requested else 'Clustering run finished'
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
            self.statusBar().showMessage('Cancelling the current run before closing...')
            event.ignore()
            return
        super().closeEvent(event)

    def _dataset_picture(self, config):
        if config.definition_id != IMAGE_ID:
            return None
        key = (config.definition_id, repr(config.parameters))
        cached = self._dataset_previews.get(config.id)
        if cached is not None and cached[0] == key:
            return cached[1]
        try:
            pixmap = image_pixmap(deepcopy(config.parameters))
        except (KeyError, ValueError, TypeError, OverflowError, MemoryError):
            pixmap = None
        self._dataset_previews[config.id] = (key, pixmap)
        return pixmap

    def _dataset_result(self, config):
        parameters = deepcopy(config.parameters)
        if config.definition_id == MERGED_DATASET_ID:
            return generate_merged_dataset(parameters, sample_limit=PREVIEW_SAMPLE_LIMIT)
        if parameters.get('n_samples', 0) > PREVIEW_SAMPLE_LIMIT:
            parameters['n_samples'] = PREVIEW_SAMPLE_LIMIT
        return GenerationStrategiesManager.create(config.definition_id).generate(parameters)

    def refresh_datasets(self):
        configs = self.manager.list('dataset')
        ids = {config.id for config in configs}
        self._dataset_previews = {key: value for key, value in self._dataset_previews.items() if key in ids}
        self.dataset_cards.set_configs(configs)

    def add_dataset(self):
        if self._results_worker is not None:
            return
        dialog = GeneratorSelection(self, existing_names=self.manager.names('dataset'))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        saved = None
        try:
            saved = self.manager.add_generation(dialog.selected_config())
            self.manager.save(self.config_path)
        except (OSError, ValueError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            if saved is not None:
                self.manager.remove(saved.id)
            QMessageBox.critical(self, 'Cannot save configuration', str(error))
            return
        self.refresh_datasets()

    def add_image(self):
        if self._results_worker is not None:
            return
        path, _ = QFileDialog.getOpenFileName(self, 'Add image dataset', '', 'Images (*.png *.jpg *.jpeg *.bmp *.webp)')
        if not path:
            return
        try:
            parameters = load_image(path)
            base = Path(path).stem or 'Image'
            name = base
            suffix = 1
            names = self.manager.names('dataset')
            while name in names:
                name = f'{base}-{suffix}'
                suffix += 1
            saved = self.manager.add(SavedConfig('dataset', IMAGE_ID, name, parameters))
            try:
                self.manager.save(self.config_path)
            except (OSError, ValueError):
                self.manager.remove(saved.id)
                raise
        except (OSError, ValueError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            QMessageBox.critical(self, 'Cannot add image', str(error))
            return
        self.refresh_datasets()

    def edit_image(self, original):
        if self._results_worker is not None:
            return
        name, accepted = QInputDialog.getText(self, 'Edit image dataset', 'Name:', text=original.name)
        if not accepted:
            return
        if not name.strip():
            QMessageBox.warning(self, 'Invalid name', 'The name cannot be empty.')
            return
        updated = deepcopy(original)
        updated.name = name.strip()
        replace = QMessageBox.question(self, 'Replace image', 'Choose a replacement image?')
        if replace == QMessageBox.StandardButton.Yes:
            path, _ = QFileDialog.getOpenFileName(self, 'Replace image', '', 'Images (*.png *.jpg *.jpeg *.bmp *.webp)')
            if not path:
                return
            try:
                updated.parameters = load_image(path)
            except (OSError, ValueError) as error:
                logging.getLogger('clustsystem.ui').warning('%s', error)
                QMessageBox.critical(self, 'Cannot load image', str(error))
                return
        self._update_dataset(original, updated)

    def edit_dataset(self, config_id):
        if self._results_worker is not None:
            return
        original = self.manager.get(config_id)
        if original.definition_id == MERGED_DATASET_ID:
            name, accepted = QInputDialog.getText(self, 'Rename merged dataset', 'Name:', text=original.name)
            if accepted and name.strip():
                updated = deepcopy(original)
                updated.name = name.strip()
                self._update_dataset(original, updated)
            elif accepted:
                QMessageBox.warning(self, 'Invalid name', 'The name cannot be empty.')
            return
        if original.definition_id == IMAGE_ID:
            self.edit_image(original)
            return
        if original.definition_id not in GenerationStrategiesManager.available():
            QMessageBox.warning(self, 'Generator unavailable',
                                'This configuration cannot be edited until its generator is available.')
            return
        dialog = GeneratorSelection(self, existing_names=self.manager.names('dataset'),
                                    initial_config=original.to_generation())
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        edited = dialog.selected_config()
        updated = deepcopy(original)
        updated.name = edited.name
        updated.parameters = deepcopy(edited.parameters)
        self._update_dataset(original, updated)

    def _replace_datasets(self, removed, added):
        if self._results_worker is not None:
            return
        # Restore the entire collection and ordering if validation or persistence fails.
        before = deepcopy(self.manager._configs)
        try:
            for config in removed:
                self.manager.remove(config.id)
            for config in added:
                self.manager.add(config)
            self.manager.save(self.config_path)
        except (OSError, ValueError, KeyError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            self.manager._configs = before
            QMessageBox.critical(self, 'Cannot save configuration', str(error))
            return False
        self.refresh_datasets()
        return True

    def merge_datasets(self, source_id, target_id):
        if self._results_worker is not None:
            return
        try:
            source, target = self.manager.get(source_id), self.manager.get(target_id)
            def members(config):
                if config.definition_id == MERGED_DATASET_ID:
                    return deepcopy(config.parameters['members'])
                if config.definition_id not in GenerationStrategiesManager.available():
                    raise ValueError('Only available generated datasets can be merged.')
                return [asdict(config)]
            combined = members(source) + members(target)
            generate_merged_dataset({'members': combined}, sample_limit=PREVIEW_SAMPLE_LIMIT)
            merged = SavedConfig('dataset', MERGED_DATASET_ID, f'{source.name} + {target.name}',
                                 {'members': combined}, enabled=source.enabled or target.enabled)
        except (KeyError, ValueError, TypeError, OverflowError, MemoryError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            QMessageBox.warning(self, 'Cannot merge datasets', str(error))
            return
        self._replace_datasets([source, target], [merged])

    def split_dataset(self, config_id):
        if self._results_worker is not None:
            return
        original = self.manager.get(config_id)
        if original.definition_id != MERGED_DATASET_ID:
            return
        try:
            members = [SavedConfig(**member) for member in original.parameters['members']]
        except (KeyError, TypeError, ValueError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            QMessageBox.warning(self, 'Cannot split dataset', str(error))
            return
        self._replace_datasets([original], members)

    def set_dataset_enabled(self, config_id, enabled):
        if self._results_worker is not None:
            return
        original = self.manager.get(config_id)
        updated = deepcopy(original)
        updated.enabled = enabled
        self._update_dataset(original, updated)

    def _update_dataset(self, original, updated):
        if self._results_worker is not None:
            return
        try:
            self.manager.update(updated)
            self.manager.save(self.config_path)
        except (OSError, ValueError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            self.manager.update(original)
            QMessageBox.critical(self, 'Cannot save configuration', str(error))
            return
        self.refresh_datasets()

    def delete_dataset(self, config_id):
        if self._results_worker is not None:
            return
        original = self.manager.get(config_id)
        self.manager.remove(config_id)
        try:
            self.manager.save(self.config_path)
        except (OSError, ValueError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            self.manager.add(original)
            QMessageBox.critical(self, 'Cannot delete configuration', str(error))
            return
        self.refresh_datasets()

    def set_algorithm_enabled(self, config_id, enabled):
        if self._results_worker is not None:
            return
        original = self.manager.get(config_id)
        updated = deepcopy(original)
        updated.enabled = enabled
        try:
            self.manager.update(updated)
            self.manager.save(self.config_path)
        except (OSError, ValueError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            self.manager.update(original)
            QMessageBox.critical(self, 'Cannot save configuration', str(error))
            return
        self.refresh_algorithms()

    def edit_algorithm(self, config_id):
        if self._results_worker is not None:
            return
        original = self.manager.get(config_id)
        if original.definition_id not in AlgorithmStrategiesManager.available():
            QMessageBox.warning(self, 'Algorithm unavailable',
                                'This configuration cannot be edited until its algorithm is available.')
            return
        dialog = AlgorithmSelection(self, existing_names=self.manager.names('algorithm'),
                                    initial_config=original.to_strategy())
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        edited = dialog.selected_config()
        updated = deepcopy(original)
        updated.name = edited.name
        updated.parameters = deepcopy(edited.parameters)
        try:
            self.manager.update(updated)
            self.manager.save(self.config_path)
        except (OSError, ValueError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            self.manager.update(original)
            QMessageBox.critical(self, 'Cannot save configuration', str(error))
            return
        self.refresh_algorithms()

    def delete_algorithm(self, config_id):
        if self._results_worker is not None:
            return
        original = self.manager.get(config_id)
        if QMessageBox.question(self, 'Delete configuration',
                                f'Delete {original.name}?') != QMessageBox.StandardButton.Yes:
            return
        self.manager.remove(config_id)
        try:
            self.manager.save(self.config_path)
        except (OSError, ValueError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            self.manager.add(original)
            QMessageBox.critical(self, 'Cannot delete configuration', str(error))
            return
        self.refresh_algorithms()

    def refresh_algorithms(self):
        self.algorithm_cards.set_configs(self.manager.list('algorithm'))

    def add_algorithm(self):
        if self._results_worker is not None:
            return
        dialog = AlgorithmSelection(self, existing_names=self.manager.names('algorithm'))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        saved = None
        try:
            saved = self.manager.add_strategy(dialog.selected_config())
            self.manager.save(self.config_path)
        except (OSError, ValueError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            if saved is not None:
                self.manager.remove(saved.id)
            QMessageBox.critical(self, 'Cannot save configuration', str(error))
            return
        self.refresh_algorithms()
