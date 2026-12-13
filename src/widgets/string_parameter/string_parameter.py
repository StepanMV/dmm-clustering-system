from PySide6.QtWidgets import QWidget

from src.widgets.form_loader import load_widget_form


class StringParameter(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ui = load_widget_form(__file__, self)
