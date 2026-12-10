"""Responsive, vertically scrolling cards for saved algorithm configurations."""
from copy import deepcopy

from PySide6.QtCore import QEvent, QPoint, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy,
    QVBoxLayout, QWidget,
)

from src.util.algorithm_strategy_manager import AlgorithmStrategiesManager
from src.widgets.config_card.config_card import ConfigCard

class AlgorithmCards(QWidget):
    """Reflow cards into as many equally sized columns as fit the viewport."""

    addRequested = Signal()
    addImageRequested = Signal()
    mergeRequested = Signal(str, str)
    splitRequested = Signal(str)
    editRequested = Signal(str)
    deleteRequested = Signal(str)
    enabledChangeRequested = Signal(str, bool)
    MIN_CARD_WIDTH = 220
    SPACING = 12
    MARGIN = 12

    def __init__(self, parent=None, *, registry=AlgorithmStrategiesManager, kind="algorithm", picture_factory=None, preview_factory=None):
        super().__init__(parent)
        self.registry = registry
        self.kind = kind
        self.min_card_width = 300 if kind == "dataset" else self.MIN_CARD_WIDTH
        self.picture_factory = picture_factory
        self.preview_factory = preview_factory
        self._preview_check_pending = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self.scroll)
        self.contents = QWidget()
        self.contents.setMinimumWidth(0)
        self.contents.installEventFilter(self)
        contents_layout = QVBoxLayout(self.contents)
        contents_layout.setContentsMargins(self.MARGIN, self.MARGIN, self.MARGIN, self.MARGIN)
        self.grid = QGridLayout()
        self.grid.setSpacing(self.SPACING)
        self.grid.setContentsMargins(0, 0, 0, 0)
        contents_layout.addLayout(self.grid)
        contents_layout.addStretch(1)
        self.scroll.setWidget(self.contents)
        self.scroll.viewport().installEventFilter(self)
        self.scroll.verticalScrollBar().valueChanged.connect(self._schedule_previews)
        self.cards = []
        self._merge_source = None
        self.add_button = QPushButton('+\nAdd algorithm')
        if kind == 'dataset':
            self.add_button.setText('Add dataset')
        self.add_button.setObjectName('addAlgorithmCard')
        self.add_button.setMinimumHeight(140)
        self.add_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.add_button.clicked.connect(self.addRequested.emit)
        self.add_buttons = [self.add_button]
        if kind == 'dataset':
            self.image_button = QPushButton('+\nAdd image')
            self.image_button.setObjectName('addImageCard')
            self.image_button.setMinimumHeight(140)
            self.image_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            self.image_button.clicked.connect(self.addImageRequested.emit)
            self.add_buttons.append(self.image_button)
        self._columns = 0
        self._reflow()

    def set_configs(self, configs):
        self._merge_source = None
        for card in self.cards:
            self.grid.removeWidget(card)
            card.hide()
            card.deleteLater()
        self.cards = []
        for config in configs:
            try:
                name = 'Merged dataset' if config.definition_id == '__merged_dataset__' else 'Image' if config.kind == 'dataset' and config.definition_id == 'image' else self.registry.get_description(config.definition_id).name
            except KeyError:
                name = f'{config.definition_id} (unavailable)'
            generated = self.kind == 'dataset' and config.definition_id != 'image'
            picture = self.picture_factory(config) if self.picture_factory and not generated else None
            snapshot = deepcopy(config) if generated and self.preview_factory else None
            factory = (lambda config=snapshot: self.preview_factory(config)) if snapshot is not None else None
            card = ConfigCard(config, name, self.contents, picture=picture, preview_factory=factory)
            if config.definition_id not in self.registry.available() and config.definition_id != '__merged_dataset__':
                card.merge_button.setEnabled(False)
                card.merge_button.setToolTip('Generator is unavailable')
            self.cards.append(card)
        for card in self.cards:
            card.mergeRequested.connect(self._select_merge)
            card.splitRequested.connect(self.splitRequested.emit)
            card.editRequested.connect(self.editRequested.emit)
            card.deleteRequested.connect(self.deleteRequested.emit)
            card.enabledChangeRequested.connect(self.enabledChangeRequested.emit)
        self._reflow(force=True)
        self._schedule_previews()

    def _select_merge(self, config_id):
        if self._merge_source is None:
            self._merge_source = config_id
        elif self._merge_source == config_id:
            self._merge_source = None
        else:
            source = self._merge_source
            self._merge_source = None
            self.mergeRequested.emit(source, config_id)
        for card in self.cards:
            if card.merge_eligible:
                card.merge_button.setText('Merge' if self._merge_source is None else
                                          'Cancel' if card.config_id == self._merge_source else 'Apply')

    def eventFilter(self, watched, event):
        if watched is self.scroll.viewport() and event.type() == QEvent.Type.Resize:
            self._reflow()
        if watched is self.scroll.viewport() and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._schedule_previews()
        if watched is self.contents and event.type() == QEvent.Type.LayoutRequest:
            self._schedule_previews()
        return super().eventFilter(watched, event)

    def _reflow(self, force=False):
        width = max(0, self.scroll.viewport().width() - 2 * self.MARGIN)
        columns = max(1, (width + self.SPACING) // (self.min_card_width + self.SPACING))
        if columns == self._columns and not force:
            return
        while self.grid.count():
            self.grid.takeAt(0)
        for column in range(self._columns):
            self.grid.setColumnStretch(column, 0)
        self._columns = columns
        for column in range(columns):
            self.grid.setColumnStretch(column, 1)
        for index, widget in enumerate([*self.cards, *self.add_buttons]):
            self.grid.addWidget(widget, index // columns, index % columns)

    def _schedule_previews(self, *args):
        if not self._preview_check_pending:
            self._preview_check_pending = True
            QTimer.singleShot(0, self._load_visible_previews)

    def _load_visible_previews(self):
        self._preview_check_pending = False
        viewport = self.scroll.viewport()
        if not viewport.isVisible():
            return
        visible = viewport.rect()
        for card in self.cards:
            if card._preview_factory is None or card._preview_attempted or not card.isVisible():
                continue
            rect = card.rect()
            rect.moveTopLeft(card.mapTo(viewport, QPoint(0, 0)))
            if visible.intersects(rect):
                card.activate_preview()
