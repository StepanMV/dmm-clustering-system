"""Main window integration for saved algorithm configurations."""
from pathlib import Path

from PySide6.QtCore import QFile, QIODevice
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QDialog, QMainWindow, QMessageBox, QScrollArea, QWidget

from src.ui.algorithm_selection.algorithm_selection import AlgorithmSelection
from src.ui.main_window.algorithm_cards import AlgorithmCards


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
