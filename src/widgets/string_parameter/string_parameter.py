from PySide6.QtWidgets import QWidget

from src.widgets.string_parameter.ui_string_parameter import Ui_StringParameter


class StringParameter(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ui = Ui_StringParameter()
        self.ui.setupUi(self)