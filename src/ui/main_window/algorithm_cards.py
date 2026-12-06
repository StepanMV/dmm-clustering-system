"""Responsive, vertically scrolling cards for saved algorithm configurations."""
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import (
    QFrame, QGridLayout, QLabel, QPushButton, QScrollArea, QSizePolicy,
    QVBoxLayout, QWidget,
)

from src.util.strategy_manager import StrategiesManager


class AlgorithmConfigCard(QFrame):
    """Read-only summary of a saved configuration."""

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config_id = config.id
        self.setObjectName('algorithmConfigCard')
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        layout = QVBoxLayout(self)
        name = QLabel(config.name)
        name.setObjectName('configName')
        name.setTextFormat(Qt.TextFormat.PlainText)
        name.setWordWrap(True)
        font = name.font()
        font.setBold(True)
        font.setPointSize(font.pointSize() + 2)
        name.setFont(font)
        name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(name)
        try:
            algorithm_name = StrategiesManager.get_description(config.definition_id).name
        except KeyError:
            algorithm_name = f'{config.definition_id} (unavailable)'
        algorithm = QLabel(algorithm_name)
        algorithm.setObjectName('algorithmName')
        algorithm.setWordWrap(True)
        algorithm.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(algorithm)
        for key, value in config.parameters.items():
            text = f'{key}: {value}'
            label = QLabel(text)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            label.setToolTip(text)
            layout.addWidget(label)
        layout.addStretch()


class AlgorithmCards(QWidget):
    """Reflow cards into as many equally sized columns as fit the viewport."""

    addRequested = Signal()
    MIN_CARD_WIDTH = 220
    SPACING = 12
    MARGIN = 12

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self.scroll)
        self.contents = QWidget()
        self.contents.setMinimumWidth(0)
        contents_layout = QVBoxLayout(self.contents)
        contents_layout.setContentsMargins(self.MARGIN, self.MARGIN, self.MARGIN, self.MARGIN)
        self.grid = QGridLayout()
        self.grid.setSpacing(self.SPACING)
        self.grid.setContentsMargins(0, 0, 0, 0)
        contents_layout.addLayout(self.grid)
        contents_layout.addStretch(1)
        self.scroll.setWidget(self.contents)
        self.scroll.viewport().installEventFilter(self)
        self.cards = []
        self.add_button = QPushButton('+\nAdd algorithm')
        self.add_button.setObjectName('addAlgorithmCard')
        self.add_button.setMinimumHeight(140)
        self.add_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.add_button.clicked.connect(self.addRequested.emit)
        self._columns = 0
        self._reflow()

    def set_configs(self, configs):
        for card in self.cards:
            self.grid.removeWidget(card)
            card.hide()
            card.deleteLater()
        self.cards = [AlgorithmConfigCard(config, self.contents) for config in configs]
        self._reflow(force=True)

    def eventFilter(self, watched, event):
        if watched is self.scroll.viewport() and event.type() == QEvent.Type.Resize:
            self._reflow()
        return super().eventFilter(watched, event)

    def _reflow(self, force=False):
        width = max(0, self.scroll.viewport().width() - 2 * self.MARGIN)
        columns = max(1, (width + self.SPACING) // (self.MIN_CARD_WIDTH + self.SPACING))
        if columns == self._columns and not force:
            return
        while self.grid.count():
            self.grid.takeAt(0)
        for column in range(self._columns):
            self.grid.setColumnStretch(column, 0)
        self._columns = columns
        for column in range(columns):
            self.grid.setColumnStretch(column, 1)
        for index, widget in enumerate([*self.cards, self.add_button]):
            self.grid.addWidget(widget, index // columns, index % columns)
