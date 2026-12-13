"""Generator selection dialog and dataset preview."""
from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import QEvent, QFile, QIODevice, QTimer, Qt
from PySide6.QtGui import QIcon, QColor, QPainter
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QApplication, QDialog, QPushButton, QSplitter, QVBoxLayout

import src.generation
from src.core.generation_strategy_manager import GenerationStrategiesManager
from src.ui.generator_selection.preview import PREVIEW_SAMPLE_LIMIT
from src.widgets.interactive_preview.interactive_preview import InteractivePreview
from src.widgets.strategy_parameters.strategy_parameters import StrategyParameters


class GeneratorSelection(QDialog):
    PREVIEW_SAMPLE_LIMIT = PREVIEW_SAMPLE_LIMIT

    def __init__(self, parent=None, *, existing_names=(), initial_config=None):
        super().__init__(parent)
        self.setWindowTitle('Generator selection')
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1000, 650)
        loader = QUiLoader()
        loader.registerCustomWidget(InteractivePreview)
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
        self.preview = self.ui.findChild(InteractivePreview, 'graphics_view')
        self.prev_button = self.ui.findChild(QPushButton, 'previous_button')
        self.next_button = self.ui.findChild(QPushButton, 'next_button')
        self.confirm_button = self.ui.findChild(QPushButton, 'confirm_button')
        self.cancel_button = self.ui.findChild(QPushButton, 'cancel_button')
        for button, icon in ((self.prev_button, 'previous'), (self.next_button, 'next')):
            button.setFixedSize(36, 48)
            normal_icon = QIcon(f':/icons/{icon}.png')
            disabled_pixmap = normal_icon.pixmap(24, 24)
            painter = QPainter(disabled_pixmap)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            painter.fillRect(disabled_pixmap.rect(), QColor('#bfc4ca'))
            painter.end()
            normal_icon.addPixmap(disabled_pixmap, QIcon.Mode.Disabled)
            button.setIcon(normal_icon)
            button.setText('')
            button.setStyleSheet('QPushButton { background: #f2f5f8; border: 1px solid #bbc5ce; '
                                 'border-radius: 8px; } QPushButton:hover { background: #dcecff; } '
                                 'QPushButton:pressed { background: #accff3; } '
                                 'QPushButton:disabled { background: #e5e5e5; border-color: #d0d0d0; } '
                                 'QPushButton:focus { border: 2px solid #5794d8; }')
        self._splitter_user_moved = False
        self.splitter.splitterMoved.connect(self._splitter_moved)
        QTimer.singleShot(0, self._adapt_splitter)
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
        self.parameter_editor.parameterChanged.connect(self._parameter_changed)
        self.prev_button.clicked.connect(lambda: self._select(self._index - 1))
        self.next_button.clicked.connect(lambda: self._select(self._index + 1))
        self.confirm_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        if initial_config is not None:
            if initial_config.strategy_id not in self._ids:
                raise ValueError(f'Generator unavailable: {initial_config.strategy_id}')
            self._configs[initial_config.strategy_id] = deepcopy(initial_config)
            if initial_config.strategy_id == 'make_dna':
                # Preserve the behavior of records saved before noise was exposed.
                self._configs[initial_config.strategy_id].parameters.setdefault('noise', 0.0)
            self._select(self._ids.index(initial_config.strategy_id))
        elif self._ids:
            self._select(0)
        else:
            self.confirm_button.setEnabled(False)
            self.prev_button.setEnabled(False)
            self.next_button.setEnabled(False)
            self.preview.setToolTip('No generators available.')

    def _select(self, index):
        if not self._ids:
            return
        index %= len(self._ids)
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
        self._update_transform_visibility()
        self.prev_button.setEnabled(not self._editing and len(self._ids) > 1)
        self.next_button.setEnabled(not self._editing and len(self._ids) > 1)
        if self._editing:
            for button in (self.prev_button, self.next_button):
                button.setToolTip('Navigation unavailable while editing a saved dataset')
        self.preview.setAccessibleDescription(f'Generator {index + 1} of {len(self._ids)}')
        self._update_preview()

    def _parameter_changed(self, key, value):
        if key == 'n_features':
            self._update_transform_visibility()
        self._preview_timer.start()

    def _update_transform_visibility(self):
        strategy_id = self._ids[self._index]
        description = GenerationStrategiesManager.get_description(strategy_id)
        dimensions = description.dimensions or self.parameter_editor.parameters.get('n_features', 2)
        for index, axis in enumerate('xyz'):
            for kind in ('scale', 'offset'):
                widget = self.parameter_editor.parameter_widgets.get(f'{kind}_{axis}')
                if widget is not None:
                    widget.setVisible(dimensions <= 3 and index < dimensions)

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
            self.preview.set_result(result)
            dimensions = result.points.shape[1]
        except (ValueError, TypeError, OverflowError, MemoryError) as error:
            self.preview.clear()
            self.preview.setToolTip(f'Preview unavailable: {error}')
            self.confirm_button.setEnabled(False)
            return
        note = 'Showing first three dimensions.' if dimensions > 3 else 'Dataset preview'
        if original_count > self.PREVIEW_SAMPLE_LIMIT:
            note += f' Preview limited to {self.PREVIEW_SAMPLE_LIMIT} samples per generator.'
        self.preview.setToolTip(note)
        self.confirm_button.setEnabled(True)

    def _splitter_moved(self, *_):
        self._splitter_user_moved = True

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'splitter'):
            QTimer.singleShot(0, self._adapt_splitter)

    def _adapt_splitter(self):
        if self._splitter_user_moved:
            return
        available = max(0, self.splitter.width() - self.splitter.handleWidth())
        # Leave room for the two navigation buttons and the action row.
        desired = min(max(0, self.splitter.height() + 20), max(0, available - 250))
        self.splitter.setSizes([available - desired, desired])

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
