"""Saved algorithm configuration actions."""
from copy import deepcopy
import logging
from PySide6.QtCore import QObject
from PySide6.QtWidgets import QDialog, QMessageBox
from src.core.algorithm_strategy_manager import AlgorithmStrategiesManager
from src.ui.algorithm_selection.algorithm_selection import AlgorithmSelection


class AlgorithmController(QObject):
    def __init__(self, window, cards):
        super().__init__(window)
        self.window = window
        self.manager = window.manager
        self.config_path = window.config_path
        self.cards = cards
        cards.addRequested.connect(self.add_algorithm)
        cards.editRequested.connect(self.edit_algorithm)
        cards.deleteRequested.connect(self.delete_algorithm)
        cards.enabledChangeRequested.connect(self.set_algorithm_enabled)
        self.refresh_algorithms()

    def set_algorithm_enabled(self, config_id, enabled):
        if self.window._results_worker is not None:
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
            QMessageBox.critical(self.window, 'Cannot save configuration', str(error))
            return
        self.refresh_algorithms()

    def edit_algorithm(self, config_id):
        if self.window._results_worker is not None:
            return
        original = self.manager.get(config_id)
        if original.definition_id not in AlgorithmStrategiesManager.available():
            QMessageBox.warning(self.window, 'Algorithm unavailable',
                                'This configuration cannot be edited until its algorithm is available.')
            return
        dialog = AlgorithmSelection(self.window, existing_names=self.manager.names('algorithm'),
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
            QMessageBox.critical(self.window, 'Cannot save configuration', str(error))
            return
        self.refresh_algorithms()

    def delete_algorithm(self, config_id):
        if self.window._results_worker is not None:
            return
        original = self.manager.get(config_id)
        if QMessageBox.question(self.window, 'Delete configuration',
                                f'Delete {original.name}?') != QMessageBox.StandardButton.Yes:
            return
        self.manager.remove(config_id)
        try:
            self.manager.save(self.config_path)
        except (OSError, ValueError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            self.manager.add(original)
            QMessageBox.critical(self.window, 'Cannot delete configuration', str(error))
            return
        self.refresh_algorithms()

    def refresh_algorithms(self):
        self.cards.set_configs(self.manager.list('algorithm'))

    def add_algorithm(self):
        if self.window._results_worker is not None:
            return
        dialog = AlgorithmSelection(self.window, existing_names=self.manager.names('algorithm'))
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
            QMessageBox.critical(self.window, 'Cannot save configuration', str(error))
            return
        self.refresh_algorithms()
