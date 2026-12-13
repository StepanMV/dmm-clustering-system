"""AlgorithmStrategy selection dialog with a feature table and parameter editor."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import (
    QAbstractTableModel, QFile, QIODevice, QModelIndex, QSortFilterProxyModel, Qt,
)
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QDialog, QHeaderView, QLabel, QLineEdit,
    QStyledItemDelegate, QStyle, QStyleOptionButton, QStyleOptionViewItem,
    QPushButton, QSplitter, QTableView, QVBoxLayout,
)

import src.algorithms  # Register the available strategies in the shared registry.
from src.util.algorithm_strategy_manager import AlgorithmStrategiesManager, AlgorithmStrategyConfig
from src.widgets.strategy_parameters.strategy_parameters import StrategyParameters


# The parameter count is a literature characteristic, not the number of controls.
_COLUMNS = (
    ('Algorithm', None),
    ('Category', 'category'),
    ('Year', 'publication_year'),
    ('Large datasets', 'large_dataset'),
    ('High dimensional', 'high_dimensional'),
    ('Streaming', 'stream_data'),
    ('Spatial', 'spatial_data'),
    ('Handles noise', 'handling_noise'),
    ('Arbitrary shape', 'arbitrary_shape'),
    ('Order independent', 'sequence_independent'),
    ('Scalability', 'scalability'),
    ('Parameters', 'parameters'),
    ('Time complexity', 'time_complexity'),
    ('Complexity class', 'time_complexity_class'),
    ('Data type', 'data_type'),
)
_BOOLEAN_FIELDS = frozenset({
    'large_dataset', 'high_dimensional', 'stream_data', 'spatial_data',
    'handling_noise', 'arbitrary_shape', 'sequence_independent',
})
_ID_ROLE = Qt.ItemDataRole.UserRole
_VALUE_ROLE = Qt.ItemDataRole.UserRole + 1


class CenteredCheckBoxDelegate(QStyledItemDelegate):
    """Paint boolean feature indicators in the center of their table cells."""

    def paint(self, painter, option, index):
        check_state = index.data(Qt.ItemDataRole.CheckStateRole)
        if check_state is None:
            return super().paint(painter, option, index)
        style = option.widget.style() if option.widget else QApplication.style()
        background = QStyleOptionViewItem(option)
        self.initStyleOption(background, index)
        background.features &= ~QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
        background.text = ''
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, background, painter, option.widget)

        item = QStyleOptionButton()
        item.state = option.state & QStyle.StateFlag.State_Enabled
        item.state |= (QStyle.StateFlag.State_On if check_state == Qt.CheckState.Checked
                       else QStyle.StateFlag.State_Off)
        item.palette = option.palette
        size = style.subElementRect(
            QStyle.SubElement.SE_CheckBoxIndicator, item, option.widget,
        ).size()
        item.rect = QStyle.alignedRect(option.direction, Qt.AlignmentFlag.AlignCenter,
                                      size, option.rect)
        style.drawPrimitive(QStyle.PrimitiveElement.PE_IndicatorCheckBox,
                            item, painter, option.widget)


class StrategyTableModel(QAbstractTableModel):
    """Read-only descriptions of the strategies currently registered."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._ids = list(AlgorithmStrategiesManager.available())

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._ids)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(_COLUMNS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            if 0 <= section < len(_COLUMNS):
                return _COLUMNS[section][0]
        if (role == Qt.ItemDataRole.ToolTipRole and orientation == Qt.Orientation.Horizontal
                and 0 <= section < len(_COLUMNS) and _COLUMNS[section][1] == 'parameters'):
            return 'Parameter count from the comparison table, not the number of editable settings.'
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not 0 <= index.row() < len(self._ids):
            return None
        strategy_id = self._ids[index.row()]
        description = AlgorithmStrategiesManager.get_description(strategy_id)
        field = _COLUMNS[index.column()][1]
        value = description.name if field is None else getattr(description.features, field)
        if role == _ID_ROLE:
            return strategy_id
        if role == _VALUE_ROLE:
            return value
        if role == Qt.ItemDataRole.DisplayRole:
            if value is None:
                return '—'
            if field in _BOOLEAN_FIELDS:
                return ''
            return str(value)
        if role == Qt.ItemDataRole.CheckStateRole and field in _BOOLEAN_FIELDS and value is not None:
            return Qt.CheckState.Checked if value else Qt.CheckState.Unchecked
        if role == Qt.ItemDataRole.ToolTipRole:
            if field is None:
                return f'{description.name} ({strategy_id})\n{description.text_description}'.strip()
            if value is None:
                return 'Unknown'
            if field in _BOOLEAN_FIELDS:
                return 'Yes' if value else 'No'
        if role == Qt.ItemDataRole.TextAlignmentRole and field in _BOOLEAN_FIELDS:
            return int(Qt.AlignmentFlag.AlignCenter)
        return None


class StrategyFilterModel(QSortFilterProxyModel):
    """Filter by name, identifier, or displayed feature values."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._query = ''

    def set_query(self, query: str) -> None:
        if hasattr(self, 'beginFilterChange') and hasattr(self, 'endFilterChange'):
            self.beginFilterChange()
            self._query = query.strip().casefold()
            self.endFilterChange()
        else:
            self._query = query.strip().casefold()
            self.invalidateFilter()

    def filterAcceptsRow(self, source_row, source_parent):
        if not self._query:
            return True
        model = self.sourceModel()
        first = model.index(source_row, 0, source_parent)
        values = [model.data(first, _ID_ROLE)]
        values.extend(model.data(model.index(source_row, column, source_parent), _VALUE_ROLE)
                      for column in range(model.columnCount()))
        return any(self._query in str(value).casefold() for value in values if value is not None)

    def lessThan(self, left, right):
        a = self.sourceModel().data(left, _VALUE_ROLE)
        b = self.sourceModel().data(right, _VALUE_ROLE)
        if a is None or b is None:
            return a is not None and b is None
        if isinstance(a, str) and isinstance(b, str):
            return a.casefold() < b.casefold()
        return a < b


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

        self.table = self.ui.findChild(QTableView, 'table_algorithms')
        self.search = self.ui.findChild(QLineEdit, 'edit_search')
        self.count_label = self.ui.findChild(QLabel, 'label_count')
        self.confirm_button = self.ui.findChild(QPushButton, 'button_confirm')
        self.cancel_button = self.ui.findChild(QPushButton, 'button_cancel')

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
