"""Generator selection dialog and dataset preview."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QEvent, QFile, QIODevice, QTimer, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QApplication, QDialog, QGraphicsScene, QLabel, QPushButton, QSplitter, QVBoxLayout

import src.generation
from src.util.generation_strategy_manager import GenerationStrategiesManager
from src.widgets.square_graphics_view.square_graphics_view import SquareGraphicsView
from src.widgets.strategy_parameters.strategy_parameters import StrategyParameters


class GeneratorSelection(QDialog):
    PREVIEW_SAMPLE_LIMIT = 2000

    def __init__(self, parent=None, *, existing_names=(), initial_config=None):
        super().__init__(parent)
        self.setWindowTitle('Generator selection')
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1000, 650)
        loader = QUiLoader()
        loader.registerCustomWidget(SquareGraphicsView)
        file = QFile(str(Path(__file__).with_suffix('.ui')))
        if not file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError(f'Cannot open generator form: {file.errorString()}')
        try:
            self.ui = loader.load(file, self)
        finally:
            file.close()
        if self.ui is None:
            raise RuntimeError('Cannot load generator form')
        layout = QVBoxLayout(self)
        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.parameter_editor = StrategyParameters(parent=self.splitter)
        self.splitter.addWidget(self.parameter_editor)
        self.splitter.addWidget(self.ui)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 3)
        layout.addWidget(self.splitter)
        self.preview = self.ui.findChild(SquareGraphicsView, 'graphics_view')
        self.prev_button = self.ui.findChild(QPushButton, 'button_prev')
        self.next_button = self.ui.findChild(QPushButton, 'button_next')
        self.confirm_button = self.ui.findChild(QPushButton, 'button_confirm')
        self.cancel_button = self.ui.findChild(QPushButton, 'button_cancel')
        self.position_label = self.ui.findChild(QLabel, 'label_position')
        self.status_label = self.ui.findChild(QLabel, 'label_preview_status')
        for button in (self.prev_button, self.next_button):
            button.setMinimumWidth(38)
            font = button.font()
            font.setPointSize(20)
            button.setFont(font)
        self.scene = QGraphicsScene(self)
        self.preview.view.setScene(self.scene)
        self.preview.view.viewport().installEventFilter(self)
        self._ids = list(GenerationStrategiesManager.available())
        self._existing_names = set(existing_names)
        self._configs = {}
        self._result = None
        self._index = -1
        self._editing = initial_config is not None
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(250)
        self._preview_timer.timeout.connect(self._update_preview)
        self.parameter_editor.parameterChanged.connect(lambda *_: self._preview_timer.start())
        self.prev_button.clicked.connect(lambda: self._select(self._index - 1))
        self.next_button.clicked.connect(lambda: self._select(self._index + 1))
        self.confirm_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        if initial_config is not None:
            if initial_config.strategy_id not in self._ids:
                raise ValueError(f'Generator unavailable: {initial_config.strategy_id}')
            self._configs[initial_config.strategy_id] = deepcopy(initial_config)
            self._select(self._ids.index(initial_config.strategy_id))
        elif self._ids:
            self._select(0)
        else:
            self.confirm_button.setEnabled(False)
            self.prev_button.setEnabled(False)
            self.next_button.setEnabled(False)
            self.status_label.setText('No generators available.')

    def _select(self, index):
        if not 0 <= index < len(self._ids):
            return
        self._preview_timer.stop()
        self._index = index
        strategy_id = self._ids[index]
        if strategy_id not in self._configs:
            config = GenerationStrategiesManager.create_config(strategy_id)
            base = GenerationStrategiesManager.get_description(strategy_id).name
            used = self._existing_names | {item.name for item in self._configs.values()}
            config.name = base
            suffix = 1
            while config.name in used:
                config.name = f'{base}-{suffix}'
                suffix += 1
            self._configs[strategy_id] = config
        self.parameter_editor.set_strategy(GenerationStrategiesManager.get_params(strategy_id),
                                           GenerationStrategiesManager.get_description(strategy_id),
                                           self._configs[strategy_id])
        self.position_label.setText(f'{index + 1} / {len(self._ids)}')
        self.prev_button.setEnabled(not self._editing and index > 0)
        self.next_button.setEnabled(not self._editing and index + 1 < len(self._ids))
        self._update_preview()

    def _update_preview(self):
        if self._index < 0:
            return
        strategy_id = self._ids[self._index]
        config = deepcopy(self._configs[strategy_id].parameters)
        original_count = config.get('n_samples', 0)
        if original_count > self.PREVIEW_SAMPLE_LIMIT:
            config['n_samples'] = self.PREVIEW_SAMPLE_LIMIT
        try:
            result = GenerationStrategiesManager.create(strategy_id).generate(config)
            points = result.points
            if not len(points) or points.shape[1] < 1 or not np.isfinite(points).all():
                raise ValueError('Preview requires finite, nonempty points')
            figure = Figure(figsize=(5, 5), dpi=110, layout='constrained')
            FigureCanvasAgg(figure)
            axes = figure.add_subplot(111)
            y = points[:, 1] if points.shape[1] > 1 else np.zeros(len(points))
            axes.scatter(points[:, 0], y, s=8, alpha=0.6, color='#315b7d', linewidths=0)
            axes.set_xlabel('Dimension 1')
            axes.set_ylabel('Dimension 2' if points.shape[1] > 1 else 'Zero')
            axes.grid(True, alpha=0.15)
            data = BytesIO()
            figure.savefig(data, format='png')
            pixmap = QPixmap()
            if not pixmap.loadFromData(data.getvalue(), 'PNG'):
                raise ValueError('Could not render preview')
        except (ValueError, TypeError, OverflowError, MemoryError) as error:
            self.scene.clear()
            self.status_label.setText(f'Preview unavailable: {error}')
            self.confirm_button.setEnabled(False)
            return
        self.scene.clear()
        self.scene.addPixmap(pixmap)
        self.scene.setSceneRect(self.scene.itemsBoundingRect())
        self.preview.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        note = 'Showing first two dimensions.' if points.shape[1] > 2 else 'Preview'
        if original_count > self.PREVIEW_SAMPLE_LIMIT:
            note += f' Preview limited to {self.PREVIEW_SAMPLE_LIMIT} samples per generator.'
        self.status_label.setText(note)
        self.confirm_button.setEnabled(True)

    def eventFilter(self, watched, event):
        if (hasattr(self, 'preview') and watched is self.preview.view.viewport()
                and event.type() == QEvent.Type.Resize and not self.scene.sceneRect().isEmpty()):
            self.preview.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        return super().eventFilter(watched, event)

    def accept(self):
        focused = QApplication.focusWidget()
        if focused is not None and self.isAncestorOf(focused):
            focused.clearFocus()
        if self._preview_timer.isActive():
            self._preview_timer.stop()
            self._update_preview()
        if self._index < 0 or not self.confirm_button.isEnabled():
            return
        self._result = deepcopy(self._configs[self._ids[self._index]])
        super().accept()

    def reject(self):
        self._result = None
        super().reject()

    def selected_config(self):
        return deepcopy(self._result)
