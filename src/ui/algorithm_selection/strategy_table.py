from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSortFilterProxyModel, Qt
from PySide6.QtWidgets import (QApplication, QStyledItemDelegate, QStyle,
                              QStyleOptionButton, QStyleOptionViewItem)

from src.core.algorithm_strategy_manager import AlgorithmStrategiesManager


# The parameter count is a literature characteristic, not the number of controls.
_FEATURE_TEXT = {
    'Hierarchical': 'Иерархическая', 'Grid': 'Сеточная',
    'Partitioning': 'Разбиение', 'Density': 'Плотностная', 'Model': 'Модельная',
    'Low': 'Низкая', 'Intermediate': 'Средняя', 'High': 'Высокая',
    'Numerical': 'Числовые', 'Discrete': 'Дискретные', 'Mixed': 'Смешанные',
}

_COLUMNS = (
    ('Алгоритм', None),
    ('Категория', 'category'),
    ('Год', 'publication_year'),
    ('Большие наборы данных', 'large_dataset'),
    ('Высокая размерность', 'high_dimensional'),
    ('Потоковые данные', 'stream_data'),
    ('Пространственные данные', 'spatial_data'),
    ('Обработка шума', 'handling_noise'),
    ('Произвольная форма', 'arbitrary_shape'),
    ('Независимость от порядка', 'sequence_independent'),
    ('Масштабируемость', 'scalability'),
    ('Параметры', 'parameters'),
    ('Временная сложность', 'time_complexity'),
    ('Класс сложности', 'time_complexity_class'),
    ('Тип данных', 'data_type'),
)
_BOOLEAN_FIELDS = frozenset({
    'large_dataset', 'high_dimensional', 'stream_data', 'spatial_data',
    'handling_noise', 'arbitrary_shape', 'sequence_independent',
})
_ID_ROLE = Qt.ItemDataRole.UserRole
_VALUE_ROLE = Qt.ItemDataRole.UserRole + 1


class CenteredCheckBoxDelegate(QStyledItemDelegate):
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
            return 'Количество параметров из сравнительной таблицы, а не число редактируемых настроек.'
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
            return _FEATURE_TEXT.get(value, str(value)) if field is not None else str(value)
        if role == Qt.ItemDataRole.CheckStateRole and field in _BOOLEAN_FIELDS and value is not None:
            return Qt.CheckState.Checked if value else Qt.CheckState.Unchecked
        if role == Qt.ItemDataRole.ToolTipRole:
            if field is None:
                return f'{description.name} ({strategy_id})\n{description.text_description}'.strip()
            if value is None:
                return 'Неизвестно'
            if field in _BOOLEAN_FIELDS:
                return 'Да' if value else 'Нет'
        if role == Qt.ItemDataRole.TextAlignmentRole and field in _BOOLEAN_FIELDS:
            return int(Qt.AlignmentFlag.AlignCenter)
        return None


class StrategyFilterModel(QSortFilterProxyModel):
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
        values.extend(model.data(model.index(source_row, column, source_parent), Qt.ItemDataRole.DisplayRole)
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


