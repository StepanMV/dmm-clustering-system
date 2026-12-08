"""Main window integration for saved algorithm configurations."""
from pathlib import Path
from copy import deepcopy

from PySide6.QtCore import QFile, QIODevice
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QDialog, QMainWindow, QMessageBox, QScrollArea, QWidget

from src.ui.algorithm_selection.algorithm_selection import AlgorithmSelection
from src.ui.main_window.algorithm_cards import AlgorithmCards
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

    def set_algorithm_enabled(self, config_id, enabled):
        original = self.manager.get(config_id)
        updated = deepcopy(original)
        updated.enabled = enabled
        try:
            self.manager.update(updated)
            self.manager.save(self.config_path)
        except (OSError, ValueError) as error:
            self.manager.update(original)
            QMessageBox.critical(self, 'Cannot save configuration', str(error))
            return
        self.refresh_algorithms()

    def edit_algorithm(self, config_id):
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
            self.manager.update(original)
            QMessageBox.critical(self, 'Cannot save configuration', str(error))
            return
        self.refresh_algorithms()

    def delete_algorithm(self, config_id):
        original = self.manager.get(config_id)
        self.manager.remove(config_id)
        try:
            self.manager.save(self.config_path)
        except (OSError, ValueError) as error:
            self.manager.add(original)
            QMessageBox.critical(self, 'Cannot delete configuration', str(error))
            return
        self.refresh_algorithms()

    def refresh_algorithms(self):
        self.algorithm_cards.set_configs(self.manager.list('algorithm'))

    def add_algorithm(self):
        dialog = AlgorithmSelection(self, existing_names=self.manager.names('algorithm'))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        saved = None
        try:
            saved = self.manager.add_strategy(dialog.selected_config())
            self.manager.save(self.config_path)
        except (OSError, ValueError) as error:
            if saved is not None:
                self.manager.remove(saved.id)
            QMessageBox.critical(self, 'Cannot save configuration', str(error))
            return
        self.refresh_algorithms()
