"""AlgorithmStrategy selection dialog with a feature table and parameter editor."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import (
    QFile, QIODevice, QModelIndex, Qt,
)
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QDialog, QHeaderView, QLabel, QLineEdit,
    QPushButton, QSplitter, QTableView, QVBoxLayout,
)

import src.algorithms  # Register the available strategies in the shared registry.
from src.core.algorithm_strategy_manager import AlgorithmStrategiesManager, AlgorithmStrategyConfig
from src.widgets.strategy_parameters.strategy_parameters import StrategyParameters


from src.ui.algorithm_selection.strategy_table import (
    StrategyTableModel, StrategyFilterModel, CenteredCheckBoxDelegate,
    _COLUMNS, _BOOLEAN_FIELDS, _ID_ROLE,
)


class AlgorithmSelection(QDialog):
    """Choose and configure a strategy; cancellation returns no configuration.

    Call ``exec()`` and then ``selected_config()``. Edits are retained when
    switching between rows, and confirmation returns an independent snapshot.
    """

    def __init__(self, parent=None, *, existing_names=(), initial_config=None):
        super().__init__(parent)
        self._existing_names = set(existing_names)
        ui_file = QFile(str(Path(__file__).with_suffix('.ui')))
        if not ui_file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError(f'Cannot open algorithm selection form: {ui_file.errorString()}')
        try:
            self.ui = QUiLoader().load(ui_file, self)
        finally:
            ui_file.close()
        if self.ui is None:
            raise RuntimeError('Cannot load algorithm selection form')

        self.setWindowTitle('Algorithm selection')
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1100, 600)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(9, 9, 9, 9)
        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.parameter_editor = StrategyParameters(parent=self.splitter)
        self.splitter.addWidget(self.parameter_editor)
        self.splitter.addWidget(self.ui)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 3)
        layout.addWidget(self.splitter)
        self.parameter_editor.hide()

        self.table = self.ui.findChild(QTableView, 'algorithm_table')
        self.search = self.ui.findChild(QLineEdit, 'search_edit')
        self.count_label = self.ui.findChild(QLabel, 'count_label')
        self.confirm_button = self.ui.findChild(QPushButton, 'confirm_button')
        self.cancel_button = self.ui.findChild(QPushButton, 'cancel_button')

        self.model = StrategyTableModel(self)
        self.proxy_model = StrategyFilterModel(self)
        self.proxy_model.setSourceModel(self.model)
        self.table.setModel(self.proxy_model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.verticalHeader().hide()
        self._checkbox_delegate = CenteredCheckBoxDelegate(self.table)
        for column, (_, field) in enumerate(_COLUMNS):
            if field in _BOOLEAN_FIELDS:
                self.table.setItemDelegateForColumn(column, self._checkbox_delegate)

        self._configs: dict[str, AlgorithmStrategyConfig] = {}
        self._selected_id: str | None = None
        self._result_config: AlgorithmStrategyConfig | None = None
        self._parameter_pane_initialized = False
        self.confirm_button.setEnabled(False)
        self.table.selectionModel().currentRowChanged.connect(self._selection_changed)
        self.search.textChanged.connect(self._search_changed)
        self.confirm_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        self._update_count()
        if initial_config is not None:
            self._configs[initial_config.strategy_id] = deepcopy(initial_config)
            for row in range(self.proxy_model.rowCount()):
                index = self.proxy_model.index(row, 0)
                if index.data(_ID_ROLE) == initial_config.strategy_id:
                    self.table.setCurrentIndex(index)
                    self.table.selectRow(row)
                    break
            else:
                raise ValueError(f'Algorithm unavailable: {initial_config.strategy_id}')
            self.table.setEnabled(False)
            self.search.setEnabled(False)

    def _selection_changed(self, current, _previous):
        if not current.isValid():
            self._selected_id = None
            self.confirm_button.setEnabled(False)
            self.parameter_editor.hide()
            return
        strategy_id = current.data(_ID_ROLE)
        if strategy_id not in self._configs:
            config = AlgorithmStrategiesManager.create_config(strategy_id)
            base_name = AlgorithmStrategiesManager.get_description(strategy_id).name
            used = self._existing_names | {item.name for item in self._configs.values()}
            config.name = base_name
            suffix = 1
            while config.name in used:
                config.name = f'{base_name}-{suffix}'
                suffix += 1
            self._configs[strategy_id] = config
        self._selected_id = strategy_id
        self.parameter_editor.set_strategy(
            AlgorithmStrategiesManager.get_params(strategy_id),
            AlgorithmStrategiesManager.get_description(strategy_id),
            self._configs[strategy_id],
        )
        self.parameter_editor.show()
        if not self._parameter_pane_initialized:
            width = self.splitter.width()
            screen = self.screen()
            desired = round(screen.availableGeometry().width() * 0.2) if screen else round(width * 0.2)
            desired = min(desired, width // 2)
            self.splitter.setSizes([desired, max(1, width - desired)])
            self._parameter_pane_initialized = True
        self.confirm_button.setEnabled(True)

    def _search_changed(self, text: str) -> None:
        self.proxy_model.set_query(text)
        self._update_count()
        if not self.table.currentIndex().isValid():
            self._selection_changed(QModelIndex(), QModelIndex())

    def _update_count(self) -> None:
        count = self.proxy_model.rowCount()
        self.count_label.setText(f'{count} algorithm' + ('' if count == 1 else 's'))

    def accept(self) -> None:
        if self._selected_id is None:
            return
        # Commit any line edit which still has keyboard focus before taking a snapshot.
        focused = QApplication.focusWidget()
        if focused is not None and self.isAncestorOf(focused):
            focused.clearFocus()
        self._result_config = deepcopy(self._configs[self._selected_id])
        super().accept()

    def reject(self) -> None:
        self._result_config = None
        super().reject()

    def selected_config(self) -> AlgorithmStrategyConfig | None:
        """Return an independent selected configuration after confirmation."""
        return deepcopy(self._result_config)
