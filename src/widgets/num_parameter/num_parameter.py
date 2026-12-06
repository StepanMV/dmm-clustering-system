import math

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
    QRegularExpression,
)
from PySide6.QtGui import QDoubleValidator, QRegularExpressionValidator

from src.widgets.num_parameter.ui_num_parameter import Ui_NumParameter


class NumParameter(QWidget):
    valueChanged = Signal(float)
    rangeChanged = Signal(float, float, float)

    SLIDER_RESOLUTION = 10000

    def __init__(self, parent=None):
        super().__init__(parent)

        self.ui = Ui_NumParameter()
        self.ui.setupUi(self)

        self.minimum = 0.0
        self.maximum = 10.0
        self.step = 0.1
        self.value = 0.0
        self.range_lock = False
        self._integer_mode = False
        self._infinity_enabled = False
        self._infinity_value = math.inf
        self.ui.check_infinity.hide()
        self.ui.check_infinity.toggled.connect(self._infinity_toggled)

        self.ui.stackedWidget.setCurrentWidget(
            self.ui.page_1_slider
        )

        self.editors = [
            self.ui.edit_value,
            self.ui.edit_min,
            self.ui.edit_max,
            self.ui.edit_step,
        ]

        for editor in self.editors:
            editor.setValidator(
                QDoubleValidator(-1e12, 1e12, 8, editor)
            )
            editor.installEventFilter(self)

        self.ui.slider_value.valueChanged.connect(
            self._slider_changed
        )

        for editor in self.editors:
            editor.editingFinished.connect(
                self._commit_editor
            )

        self._load_initial_values()

        self._update_ui()

    def eventFilter(self, obj, event):
        if obj in self.editors and not self.range_lock:

            if event.type() == QEvent.Type.FocusIn:
                self.show_settings()

            elif event.type() == QEvent.Type.FocusOut:
                QTimer.singleShot(0, self._update_page)

        return super().eventFilter(obj, event)

    def show_settings(self):
        self.ui.stackedWidget.setCurrentWidget(
            self.ui.page_2_settings
        )

    def show_slider(self):
        self.ui.stackedWidget.setCurrentWidget(
            self.ui.page_1_slider
        )

    def _update_page(self):
        focused = QApplication.focusWidget()

        if focused in self.editors:
            self.show_settings()
        else:
            self.show_slider()

    def _load_initial_values(self):

        self.minimum = self._read_number(
            self.ui.edit_min, 0.0
        )

        self.maximum = self._read_number(
            self.ui.edit_max, 10.0
        )

        self.step = self._read_number(
            self.ui.edit_step, 0.1
        )

        if self.maximum <= self.minimum:
            self.maximum = self.minimum + 10.0

        if self.step <= 0:
            self.step = 0.1

        self.value = self._read_number(
            self.ui.edit_value, self.minimum
        )

        self.value = self._normalize_value(self.value)

    @staticmethod
    def _read_number(editor, default):
        try:
            return float(editor.text())
        except ValueError:
            return default

    def _normalize_value(self, value):

        value = max(self.minimum, min(self.maximum, value))

        # Snap to nearest step relative to minimum
        steps = round((value - self.minimum) / self.step)

        value = self.minimum + steps * self.step

        # Clamp again in case rounding overshoots
        return max(self.minimum, min(self.maximum, value))

    def _slider_to_value(self, position):

        ratio = position / self.SLIDER_RESOLUTION

        value = self.minimum + ratio * (
            self.maximum - self.minimum
        )

        return self._normalize_value(value)

    def _value_to_slider(self, value):

        if self.maximum == self.minimum:
            return 0

        ratio = (value - self.minimum) / (
            self.maximum - self.minimum
        )

        return round(ratio * self.SLIDER_RESOLUTION)

    def _slider_changed(self, position):

        self.value = self._slider_to_value(position)

        self._update_value_edit()
        self.valueChanged.emit(self.value)

    def _commit_editor(self):

        editor = self.sender()

        if editor == self.ui.edit_value:

            value = self._read_number(
                editor, self.value
            )

            self.setValue(value)

        elif editor == self.ui.edit_min:

            minimum = self._read_number(
                editor, self.minimum
            )

            self.setMinimum(minimum)

        elif editor == self.ui.edit_max:

            maximum = self._read_number(
                editor, self.maximum
            )

            self.setMaximum(maximum)

        elif editor == self.ui.edit_step:

            step = self._read_number(
                editor, self.step
            )

            self.setStep(step)


    def setIntegerMode(self, enabled: bool):
        """Switch all numeric editors between integer and floating-point input."""
        self._integer_mode = bool(enabled)
        for editor in self.editors:
            if self._integer_mode:
                validator = QRegularExpressionValidator(
                    QRegularExpression(r"[+-]?[0-9]+"), editor
                )
            else:
                validator = QDoubleValidator(-1e12, 1e12, 8, editor)
            editor.setValidator(validator)
        if self._integer_mode:
            self.minimum = round(self.minimum)
            self.maximum = max(self.minimum + 1, round(self.maximum))
            self.step = max(1, round(self.step))
            self.value = self._normalize_value(round(self.value))
        self._update_ui()

    def setInfinityEnabled(self, enabled: bool, infinity_value=math.inf):
        """Show or hide the infinity option, preserving the finite value."""
        if not math.isinf(infinity_value):
            raise ValueError("infinity_value must be infinite")
        self._infinity_enabled = bool(enabled)
        self._infinity_value = float(infinity_value)
        if not enabled and self.isInfinite():
            self.setInfinite(False)
        self.ui.check_infinity.setVisible(enabled)

    def setInfinite(self, infinite: bool):
        if infinite and not self._infinity_enabled:
            raise ValueError("Infinity is not enabled")
        self.ui.check_infinity.setChecked(bool(infinite))

    def isInfinite(self):
        return self.ui.check_infinity.isChecked()

    def _infinity_toggled(self, checked):
        self.ui.edit_value.setEnabled(not checked)
        self.ui.slider_value.setEnabled(not checked)
        self.valueChanged.emit(self.getValue())

    def setValue(self, value):
        if math.isinf(value):
            if not self._infinity_enabled:
                raise ValueError("Infinity is not enabled")
            self._infinity_value = float(value)
            if self.isInfinite():
                self.valueChanged.emit(self.getValue())
            else:
                self.setInfinite(True)
            return
        if not math.isfinite(value):
            raise ValueError("Value must not be NaN")
        if self.isInfinite():
            with QSignalBlocker(self.ui.check_infinity):
                self.ui.check_infinity.setChecked(False)
            self.ui.edit_value.setEnabled(True)
            self.ui.slider_value.setEnabled(True)
        self.value = self._normalize_value(value)
        self._update_ui()
        self.valueChanged.emit(self.value)

    def setMinimum(self, minimum):

        if minimum >= self.maximum:
            minimum = self.maximum - self.step

        self.minimum = minimum

        self.value = self._normalize_value(self.value)

        self._update_ui()

        self.rangeChanged.emit(
            self.minimum,
            self.maximum,
            self.step,
        )

    def setMaximum(self, maximum):

        if maximum <= self.minimum:
            maximum = self.minimum + self.step

        self.maximum = maximum

        self.value = self._normalize_value(self.value)

        self._update_ui()

        self.rangeChanged.emit(
            self.minimum,
            self.maximum,
            self.step,
        )

    def setStep(self, step):

        if step <= 0:
            return

        self.step = step

        self.value = self._normalize_value(self.value)

        self._update_ui()

        self.rangeChanged.emit(
            self.minimum,
            self.maximum,
            self.step,
        )

    def setRangeLock(self, value: bool):
        self.ui.edit_min.setEnabled(value)
        self.ui.edit_max.setEnabled(value)
        self.ui.edit_step.setEnabled(value)
        self.range_lock = value
        if value:
            self.show_slider()

    def getValue(self):
        return self._infinity_value if self.isInfinite() else self.value

    def _update_ui(self):

        self.ui.edit_min.setText(
            self._format(self.minimum)
        )

        self.ui.edit_max.setText(
            self._format(self.maximum)
        )

        self.ui.edit_step.setText(
            self._format(self.step)
        )

        self._update_value_edit()

        with QSignalBlocker(self.ui.slider_value):
            self.ui.slider_value.setRange(
                0, self.SLIDER_RESOLUTION
            )

            self.ui.slider_value.setValue(
                self._value_to_slider(self.value)
            )

    def _update_value_edit(self):

        self.ui.edit_value.setText(
            self._format(self.value)
        )

    @staticmethod
    def _format(value):
        return f"{value:.8f}".rstrip("0").rstrip(".")