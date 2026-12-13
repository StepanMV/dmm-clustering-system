"""Reusable Designer-based card for saved configurations."""
from pathlib import Path

from PySide6.QtCore import QEvent, QFile, QIODevice, Signal, Qt
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QFrame, QGraphicsScene, QLabel, QPushButton, QVBoxLayout

from src.widgets.elided_lable.elided_lable import ElidedLabel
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
        loader = QUiLoader()
        loader.registerCustomWidget(ElidedLabel)
        loader.registerCustomWidget(SquareGraphicsView)
        file = QFile(str(Path(__file__).with_suffix('.ui')))
        if not file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError(f'Cannot open configuration card form: {file.errorString()}')
        try:
            self.ui = loader.load(file, self)
        finally:
            file.close()
        if self.ui is None:
            raise RuntimeError('Cannot load configuration card form')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.ui)
        self.name_label = self.ui.findChild(ElidedLabel, 'label_config_name')
        self.definition_label = self.ui.findChild(ElidedLabel, 'label_strategy_name')
        self.parameters_layout = self.ui.findChild(QVBoxLayout, 'layout_parameters')
        self.merge_button = self.ui.findChild(QPushButton, 'button_merge')
        self.split_button = self.ui.findChild(QPushButton, 'button_split')
        self.merge_eligible = config.kind == 'dataset' and config.definition_id != 'image'
        self.merge_button.setVisible(self.merge_eligible)
        self.split_button.setVisible(self.merge_eligible)
        self.split_button.setEnabled(config.definition_id == '__merged_dataset__')
        self.edit_button = self.ui.findChild(QPushButton, 'button_edit')
        self.delete_button = self.ui.findChild(QPushButton, 'button_delete')
        self.disable_button = self.ui.findChild(QPushButton, 'button_disable')
        self.disable_button.setText('Disable')
        self.disable_button.setFixedWidth(self.disable_button.sizeHint().width())
        self.picture = self.ui.findChild(SquareGraphicsView, 'graphics_picture')
        self.picture.view.viewport().installEventFilter(self)
        self.picture.save_button.hide()
        self.picture.copy_button.hide()
        if config.kind == 'dataset':
            self.picture.setMinimumSize(180, 180)
            outer_layout = self.ui.layout()
            outer_layout.removeWidget(self.picture)
            outer_layout.insertWidget(3, self.picture)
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
            preview = InteractivePreview(self.ui)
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
        self.ui.layout().replaceWidget(old, preview)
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
        if (hasattr(self, 'picture') and not isinstance(self.picture, InteractivePreview)
                and watched is self.picture.view.viewport()
                and event.type() == QEvent.Type.Resize and self.picture.view.scene() is not None):
            scene = self.picture.view.scene()
            self.picture.view.fitInView(scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        return super().eventFilter(watched, event)
