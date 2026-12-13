"""Reusable Designer-based card for saved configurations."""

from PySide6.QtCore import QEvent, Signal, Qt
from PySide6.QtWidgets import QFrame, QGraphicsScene, QLabel, QPushButton, QVBoxLayout, QWidget

from src.widgets.form_loader import load_widget_form
from src.widgets.elided_label.elided_label import ElidedLabel
from src.widgets.square_graphics_view.square_graphics_view import SquareGraphicsView
from src.widgets.interactive_preview.interactive_preview import InteractivePreview


class ConfigCard(QFrame):
    mergeRequested = Signal(str)
    splitRequested = Signal(str)
    editRequested = Signal(str)
    deleteRequested = Signal(str)
    enabledChangeRequested = Signal(str, bool)

    def __init__(self, config, definition_name, parent=None, *, picture=None, preview_factory=None):
        super().__init__(parent)
        self.config_id = config.id
        self._preview_factory = preview_factory
        self._preview_attempted = False
        self.ui = load_widget_form(
            __file__, self, custom_widgets=(ElidedLabel, SquareGraphicsView))
        self.name_label = self.ui.findChild(ElidedLabel, 'config_name_label')
        self.definition_label = self.ui.findChild(ElidedLabel, 'strategy_name_label')
        self.parameters_layout = self.ui.findChild(QVBoxLayout, 'parameters_layout')
        self.merge_button = self.ui.findChild(QPushButton, 'merge_button')
        self.split_button = self.ui.findChild(QPushButton, 'split_button')
        self.merge_eligible = config.kind == 'dataset' and config.definition_id != 'image'
        self.merge_button.setVisible(self.merge_eligible)
        self.split_button.setVisible(self.merge_eligible)
        self.split_button.setEnabled(config.definition_id == '__merged_dataset__')
        self.edit_button = self.ui.findChild(QPushButton, 'edit_button')
        self.delete_button = self.ui.findChild(QPushButton, 'delete_button')
        self.disable_button = self.ui.findChild(QPushButton, 'enabled_button')
        self.disable_button.setText('Disable')
        self.disable_button.setFixedWidth(self.disable_button.sizeHint().width())
        self.picture = self.ui.findChild(SquareGraphicsView, 'preview_widget')
        self.picture.view.viewport().installEventFilter(self)
        self.picture.save_button.hide()
        self.picture.copy_button.hide()
        if config.kind == 'dataset':
            self.preview_host = QWidget(self.ui)
            self.preview_host.setMinimumSize(180, 180)
            host_layout = QVBoxLayout(self.preview_host)
            host_layout.setContentsMargins(0, 0, 0, 0)
            outer_layout = self.ui.layout()
            outer_layout.removeWidget(self.picture)
            outer_layout.insertWidget(3, self.preview_host)
            host_layout.addWidget(self.picture)
            self.preview_host.installEventFilter(self)
        self.name_label.setText(config.name)
        self.definition_label.setText(definition_name)
        for key, value in config.parameters.items():
            if (config.definition_id == 'image' and key == 'data') or (config.definition_id == '__merged_dataset__' and key == 'members'):
                continue
            self.parameters_layout.addWidget(ElidedLabel(f'{key}: {value}'))
        self.parameters_layout.addStretch(1)
        self.set_enabled(config.enabled)
        self.merge_button.clicked.connect(lambda: self.mergeRequested.emit(self.config_id))
        self.split_button.clicked.connect(lambda: self.splitRequested.emit(self.config_id))
        self.edit_button.clicked.connect(lambda: self.editRequested.emit(self.config_id))
        self.delete_button.clicked.connect(lambda: self.deleteRequested.emit(self.config_id))
        self.disable_button.clicked.connect(lambda: self.enabledChangeRequested.emit(self.config_id, not self._enabled))
        if self._preview_factory is None:
            self.set_picture(picture)
        else:
            self.picture.setToolTip('Preview loads when visible')

    def activate_preview(self):
        """Create the interactive canvas only on first visibility."""
        if self._preview_factory is None or self._preview_attempted:
            return
        self._preview_attempted = True
        try:
            result = self._preview_factory()
            preview = InteractivePreview(getattr(self, 'preview_host', self.ui))
            preview.setMinimumSize(180, 180)
            preview.set_result(result)
        except (KeyError, ValueError, TypeError, OverflowError, MemoryError) as error:
            if 'preview' in locals():
                preview.deleteLater()
            self.picture.setToolTip(f'Preview unavailable: {error}')
            label = QLabel('Preview unavailable', self.picture)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setGeometry(self.picture.rect())
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            label.show()
            return
        old = self.picture
        host = getattr(self, 'preview_host', self.ui)
        host.layout().replaceWidget(old, preview)
        host.layout().activate()
        old.hide()
        old.deleteLater()
        self.picture = preview
        preview.setEnabled(self._enabled)
        preview.show()
        self._preview_factory = None

    def set_enabled(self, enabled):
        self._enabled = enabled
        self.name_label.setEnabled(enabled)
        self.definition_label.setEnabled(enabled)
        self.picture.setEnabled(enabled)
        self.edit_button.setEnabled(True)
        self.edit_button.setToolTip('Edit configuration')
        self.disable_button.setText('Disable' if enabled else 'Enable')
        self.disable_button.setToolTip('Disable configuration' if enabled else 'Disabled: click to enable')
        self.ui.setStyleSheet('QPushButton:hover { background: #dcecff; } QPushButton:pressed { background: #accff3; } QPushButton:disabled { color: #888; background: #e5e5e5; }')

    def set_picture(self, pixmap):
        if pixmap is None or pixmap.isNull():
            self.picture.hide()
            return
        scene = QGraphicsScene(self.picture)
        scene.addPixmap(pixmap)
        scene.setSceneRect(scene.itemsBoundingRect())
        self.picture.view.setScene(scene)
        self.picture.view.fitInView(scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.picture.show()

    def eventFilter(self, watched, event):
        if (watched is getattr(self, 'preview_host', None)
                and event.type() in (QEvent.Type.Resize, QEvent.Type.Show)):
            watched.setFixedHeight(max(180, watched.width()))
        if (hasattr(self, 'picture') and not isinstance(self.picture, InteractivePreview)
                and watched is self.picture.view.viewport()
                and event.type() == QEvent.Type.Resize and self.picture.view.scene() is not None):
            scene = self.picture.view.scene()
            self.picture.view.fitInView(scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        return super().eventFilter(watched, event)
