from PySide6.QtWidgets import (
    QWidget,
    QApplication,
    QLineEdit,
    QSlider
)
from PySide6.QtCore import (
    QEvent,
    QTimer,
    Signal,
    QSignalBlocker,
)
from PySide6.QtGui import QDoubleValidator

from src.widgets.bool_parameter.ui_bool_parameter import Ui_BoolParameter


class BoolParameter(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ui = Ui_BoolParameter()
        self.ui.setupUi(self)