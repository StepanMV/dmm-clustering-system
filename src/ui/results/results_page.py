"""Reusable results page for displaying clustering run output."""
from pathlib import Path

from PySide6.QtCore import QEvent, QFile, QIODevice, QPoint, QTimer, Qt, Signal
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import (QButtonGroup, QGridLayout, QGroupBox, QLabel, QPushButton,
                               QRadioButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from src.core.results_execution import ResultRecord

from src.widgets.result_card.result_card import ResultCard


class ResultsPage(QWidget):
    """Responsive, lazily rendered run results with local grouping controls."""

    runRequested = Signal()
    stopRequested = Signal()
    MIN_CARD_WIDTH = 300
    SPACING = 12
    MARGIN = 12

    def __init__(self, parent=None):
        super().__init__(parent)
        form_file = QFile(str(Path(__file__).with_suffix('.ui')))
        if not form_file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError(f'Cannot open results page form: {form_file.errorString()}')
        try:
            self.ui = QUiLoader().load(form_file, self)
        finally:
            form_file.close()
        if self.ui is None:
            raise RuntimeError('Cannot load results page form')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.ui)
        self.run_button = self.ui.findChild(QPushButton, 'run_button')
        self.clear_button = self.ui.findChild(QPushButton, 'clear_button')
        self.group_by_dataset = self.ui.findChild(QRadioButton, 'group_by_dataset_radio')
        self.group_by_algorithm = self.ui.findChild(QRadioButton, 'group_by_algorithm_radio')
        self.scroll = self.ui.findChild(QScrollArea, 'results_scroll')
        self._button_group = QButtonGroup(self)
        self._button_group.addButton(self.group_by_dataset)
        self._button_group.addButton(self.group_by_algorithm)
        self._records = []
        self._dataset_order = {}
        self._algorithm_order = {}
        self._cards_by_record = {}
        self._groups = {}
        self._preview_pending = False
        self._running = False
        self.contents = self.scroll.widget()
        self.contents_layout = self.contents.layout()
        self.scroll.viewport().installEventFilter(self)
        self.contents.installEventFilter(self)
        self.scroll.verticalScrollBar().valueChanged.connect(self._schedule_previews)
        self.run_button.clicked.connect(self._run_or_stop)
        self.clear_button.clicked.connect(self.clear_results)
        self.group_by_dataset.toggled.connect(self._change_grouping)
        self.group_by_algorithm.toggled.connect(self._change_grouping)
        self._set_empty_state()

    def set_running(self, running: bool, *, cancelling: bool = False):
        """Switch the primary action between Run and a responsive Stop control."""
        self._running = bool(running)
        self.run_button.setEnabled(True)
        self.clear_button.setEnabled(not self._running)
        self.run_button.setText('Cancelling...' if cancelling else ('Stop' if self._running else 'Run'))

    def _run_or_stop(self):
        if self._running:
            self.stopRequested.emit()
        else:
            self.runRequested.emit()

    def clear_results(self):
        """Remove all result cards without affecting the current grouping preference."""
        if self._running:
            return
        for card in self._cards_by_record.values():
            preview = getattr(card, 'preview', None)
            if preview is not None and preview._fullscreen_dialog is not None:
                preview._fullscreen_dialog.close()
        self._records.clear()
        self._cards_by_record.clear()
        self._clear_groups(preserve_cards=False)
        self._set_empty_state()

    def set_run_order(self, datasets, algorithms):
        """Keep the configuration order, independent of process completion order."""
        self._dataset_order = {config.id: index for index, config in enumerate(datasets)}
        self._algorithm_order = {config.id: index for index, config in enumerate(algorithms)}

    def _record_key(self, record):
        def key(ident, name, order):
            return (order.get(ident, len(order)), str(name).casefold(), str(ident))
        dataset = key(record.dataset_id, record.dataset_name, self._dataset_order)
        algorithm = key(record.algorithm_id, record.algorithm_name, self._algorithm_order)
        return (dataset, algorithm) if self.group_by_dataset.isChecked() else (algorithm, dataset)

    def add_result(self, record):
        """Append a result object exposing the :class:`ResultRecord` fields."""
        self._records.append(record)
        self._records.sort(key=self._record_key)
        card = ResultCard(record, self.contents)
        self._cards_by_record[id(record)] = card
        self._remove_empty_state()
        self._place_card(card, record)
        self._schedule_previews()

    def eventFilter(self, watched, event):
        if watched is self.scroll.viewport() and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._reflow_groups()
            self._schedule_previews()
        elif watched is self.contents and event.type() == QEvent.Type.LayoutRequest:
            self._schedule_previews()
        return super().eventFilter(watched, event)

    def _change_grouping(self, checked):
        if not checked:
            return
        # A grouping change intentionally reconstructs group containers, while cards/canvases survive.
        self._records.sort(key=self._record_key)
        self._clear_groups()
        self._remove_empty_state()
        for record in self._records:
            self._place_card(self._cards_by_record[id(record)], record)
        if not self._records:
            self._set_empty_state()
        self._schedule_previews()

    def _group_info(self, record):
        if self.group_by_dataset.isChecked():
            return (getattr(record, 'dataset_id', None) or 'unnamed-dataset',
                    getattr(record, 'dataset_name', None) or getattr(record, 'dataset_id', 'Unnamed'),
                    getattr(record, 'algorithm_name', None) or getattr(record, 'algorithm_id', 'Unnamed'))
        return (getattr(record, 'algorithm_id', None) or 'unnamed-algorithm',
                getattr(record, 'algorithm_name', None) or getattr(record, 'algorithm_id', 'Unnamed'),
                getattr(record, 'dataset_name', None) or getattr(record, 'dataset_id', 'Unnamed'))

    def _place_card(self, card, record):
        key, group_title, card_title = self._group_info(record)
        group = self._groups.get(key)
        if group is None:
            box = QGroupBox(group_title, self.contents)
            grid = QGridLayout(box)
            grid.setContentsMargins(10, 14, 10, 10)
            grid.setSpacing(self.SPACING)
            group = (box, grid, [])
            self._groups[key] = group
            self.contents_layout.insertWidget(self.contents_layout.count() - 1, box)
        card.set_title(card_title)
        group[2].append(card)
        group[2].sort(key=lambda item: self._record_key(item.record))
        ordered = sorted(self._groups.values(),
                         key=lambda item: self._record_key(item[2][0].record))
        for index, (box, _, _) in enumerate(ordered):
            self.contents_layout.removeWidget(box)
            self.contents_layout.insertWidget(index, box)
        self._reflow_group(group)

    def _reflow_groups(self):
        for group in self._groups.values():
            self._reflow_group(group)

    def _reflow_group(self, group):
        _, grid, cards = group
        old_columns = grid.columnCount()
        while grid.count():
            grid.takeAt(0)
        columns = self._column_count()
        for column in range(max(old_columns, columns)):
            grid.setColumnStretch(column, 0)
        for index, card in enumerate(cards):
            grid.addWidget(card, index // columns, index % columns)
        for column in range(columns):
            grid.setColumnStretch(column, 1)

    def _column_count(self):
        width = max(1, self.scroll.viewport().width() - 2 * self.MARGIN)
        return max(1, (width + self.SPACING) // (self.MIN_CARD_WIDTH + self.SPACING))

    def _clear_groups(self, *, preserve_cards=True):
        """Retain cards when regrouping; delete them with their groups when clearing."""
        for box, grid, cards in self._groups.values():
            while grid.count():
                grid.takeAt(0)
            if preserve_cards:
                for card in cards:
                    card.setParent(self.contents)
            self.contents_layout.removeWidget(box)
            box.hide()
            box.deleteLater()
        self._groups.clear()

    def _set_empty_state(self):
        if self._records or getattr(self, '_empty_label', None) is not None:
            return
        self._empty_label = QLabel('No results yet. Configure selections and choose Run.', self.contents)
        self._empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_label.setStyleSheet('color: #666; padding: 32px;')
        self.contents_layout.insertWidget(0, self._empty_label)

    def _remove_empty_state(self):
        label = getattr(self, '_empty_label', None)
        if label is not None:
            self.contents_layout.removeWidget(label)
            label.hide()
            label.deleteLater()
            self._empty_label = None

    def _schedule_previews(self, *args):
        if not self._preview_pending:
            self._preview_pending = True
            QTimer.singleShot(0, self, self._load_visible_previews)

    def _load_visible_previews(self):
        self._preview_pending = False
        viewport = self.scroll.viewport()
        if not viewport.isVisible():
            return
        visible = viewport.rect()
        for card in self._cards_by_record.values():
            if card._preview_loaded or not card.isVisible():
                continue
            rect = card.rect()
            rect.moveTopLeft(card.mapTo(viewport, QPoint(0, 0)))
            if visible.intersects(rect):
                card.activate_preview()
