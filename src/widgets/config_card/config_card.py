"""Reusable Designer-based card for saved configurations."""
from pathlib import Path

from PySide6.QtCore import QFile, QIODevice, Signal
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QFrame, QGraphicsScene, QGraphicsView, QPushButton, QVBoxLayout

from src.widgets.elided_lable.elided_lable import ElidedLabel


class ConfigCard(QFrame):
    editRequested = Signal(str)
    deleteRequested = Signal(str)
    enabledChangeRequested = Signal(str, bool)

    def __init__(self, config, definition_name, parent=None, *, picture=None):
        super().__init__(parent)
        self.config_id = config.id
        loader = QUiLoader()
        loader.registerCustomWidget(ElidedLabel)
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
        self.definition_label = self.ui.findChild(ElidedLabel, 'label_algorithm_name')
        self.parameters_layout = self.ui.findChild(QVBoxLayout, 'layout_parameters')
        self.edit_button = self.ui.findChild(QPushButton, 'button_edit')
        self.delete_button = self.ui.findChild(QPushButton, 'button_delete')
        self.disable_button = self.ui.findChild(QPushButton, 'button_disable')
        self.picture = self.ui.findChild(QGraphicsView, 'graphics_picture')
        self.name_label.setText(config.name)
        self.definition_label.setText(definition_name)
        for key, value in config.parameters.items():
            self.parameters_layout.addWidget(ElidedLabel(f'{key}: {value}'))
        self.parameters_layout.addStretch(1)
        self.set_enabled(config.enabled)
        self.edit_button.clicked.connect(lambda: self.editRequested.emit(self.config_id))
        self.delete_button.clicked.connect(lambda: self.deleteRequested.emit(self.config_id))
        self.disable_button.clicked.connect(lambda: self.enabledChangeRequested.emit(self.config_id, not self._enabled))
        self.set_picture(picture)

    def set_enabled(self, enabled):
        self._enabled = enabled
        self.name_label.setEnabled(enabled)
        self.picture.setEnabled(enabled)
        self.disable_button.setText('Disable' if enabled else 'Enable')

    def set_picture(self, pixmap):
        if pixmap is None or pixmap.isNull():
            self.picture.hide()
            return
        scene = QGraphicsScene(self.picture)
        scene.addPixmap(pixmap)
        self.picture.setScene(scene)
        self.picture.show()
