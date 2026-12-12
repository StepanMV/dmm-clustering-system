"""Lazy, interactive visualization card for one clustering run."""
from pathlib import Path

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from PySide6.QtCore import QFile, QIODevice
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from src.ui.generator_selection.preview import OTHER_COLOR, PALETTE
from src.util.generation_strategy_manager import GenerationResult
from src.widgets.interactive_preview.interactive_preview import InteractivePreview


class ResultCard(QFrame):
    """Displays result metadata and creates its Matplotlib preview on demand."""

    def __init__(self, record, parent=None):
        super().__init__(parent)
        self.record = record
        self._preview_loaded = False
        form_file = QFile(str(Path(__file__).with_suffix('.ui')))
        if not form_file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError(f'Cannot open result card form: {form_file.errorString()}')
        try:
            self.ui = QUiLoader().load(form_file, self)
        finally:
            form_file.close()
        if self.ui is None:
            raise RuntimeError('Cannot load result card form')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.ui)
        self.title_label = self.ui.findChild(QLabel, 'titleLabel')
        self.details_label = self.ui.findChild(QLabel, 'detailsLabel')
        self.status_label = self.ui.findChild(QLabel, 'statusLabel')
        self.preview_host = self.ui.findChild(QWidget, 'previewHost')
        self.preview_layout = self.preview_host.layout()
        self._populate_text()

    @staticmethod
    def _value(record, name, default=None):
        return getattr(record, name, default)

    def _populate_text(self):
        dataset = self._value(self.record, 'dataset_name') or self._value(self.record, 'dataset_id', 'Dataset')
        algorithm = self._value(self.record, 'algorithm_name') or self._value(self.record, 'algorithm_id', 'Algorithm')
        self.title_label.setText(f'{dataset} - {algorithm}')
        try:
            accuracy_text = f'{float(self._value(self.record, "accuracy")):.2f}'
        except (TypeError, ValueError):
            accuracy_text = 'N/A'
        lines = [f'Accuracy: {accuracy_text}']
        self.details_label.setToolTip('Accuracy is the fraction of clustering labels matching the reference labels; N/A means no match score was provided.')
        points = self._value(self.record, 'points')
        try:
            if points is not None and np.asarray(points).ndim == 2 and np.asarray(points).shape[1] > 3:
                lines.append('Preview: first 3 features')
        except (TypeError, ValueError):
            pass
        labels = self._value(self.record, 'labels')
        if labels is not None:
            try:
                lines.append(f'Clusters: {len(np.unique(labels))}')
            except (TypeError, ValueError):
                pass
        self.details_label.setText(' | '.join(lines))
        error = self._value(self.record, 'error')
        self.status_label.setText(f'Error: {error}' if error else 'Preview loads when visible')
        self.status_label.setStyleSheet('color: #a33;' if error else 'color: #666;')

    def set_title(self, title):
        self.title_label.setText(title)

    def activate_preview(self):
        """Build the canvas once; callers should invoke this only for visible cards."""
        if self._preview_loaded:
            return
        self._preview_loaded = True
        if self._value(self.record, 'error'):
            return
        try:
            preview = InteractivePreview(self.preview_host)
            preview.setMinimumHeight(190)
            image_shape = self._value(self.record, 'image_shape')
            if image_shape:
                self._set_image(preview, image_shape)
            else:
                preview.set_result(GenerationResult(self._value(self.record, 'points'), self._value(self.record, 'labels')))
            self.preview_layout.addWidget(preview)
            # Ensure a preview inserted after the card has been laid out
            # receives the host geometry immediately, rather than its default size.
            self.preview_layout.activate()
            self.preview = preview
            self.status_label.setText('')
        except (TypeError, ValueError, MemoryError, OverflowError) as error:
            self.status_label.setText(f'Preview unavailable: {error}')
            self.status_label.setStyleSheet('color: #a33;')

    def _set_image(self, preview, image_shape):
        """Render image clustering labels with the shared discrete palette."""
        labels = self._value(self.record, 'labels')
        if labels is None:
            raise ValueError('image results require clustering labels')
        labels = np.asarray(labels).reshape(tuple(image_shape))
        if labels.ndim != 2:
            raise ValueError('image_shape must describe a 2D label image')
        mapped, fallback = np.empty(labels.shape, dtype=int), {}
        for position, value in np.ndenumerate(labels):
            if isinstance(value, (int, np.integer)) and value >= 0:
                index = int(value)
            else:
                key = value.item() if hasattr(value, 'item') else value
                index = fallback.setdefault(key, len(fallback))
            mapped[position] = index if index < len(PALETTE) else len(PALETTE)
        cmap = ListedColormap([*PALETTE, OTHER_COLOR])
        norm = BoundaryNorm(np.arange(len(PALETTE) + 2) - .5, cmap.N)
        preview.figure.clear()
        preview.axes = preview.figure.add_subplot(111)
        preview.axes.imshow(mapped, cmap=cmap, norm=norm, interpolation='nearest')
        preview.axes.set_axis_off()
        preview.view.draw_idle()
        preview._initial = (preview.axes.get_xlim(), preview.axes.get_ylim(), None, None, None)
