"""Editor for a strategy description and its mutable configuration."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

from PySide6.QtCore import QFile, QIODevice, QObject, QSignalBlocker, Signal
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QCheckBox, QLabel, QVBoxLayout, QWidget

from src.util.strategy_manager import StrategyConfig, StrategyDescription, StrategyParam
from src.widgets.bool_parameter.bool_parameter import BoolParameter
from src.widgets.num_parameter.num_parameter import NumParameter
from src.widgets.string_parameter.string_parameter import StringParameter


class AlgorithmParameters(QWidget):
    """Display parameters and write edits into the supplied configuration.

    ``config`` may be a StrategyConfig or its mutable parameters dictionary.
    Call :meth:`set_strategy` to reuse the widget for another strategy. Numeric
    bounds describe the initial slider range, not algorithm validation rules.
    """

    parameterChanged = Signal(str, object)
    configChanged = Signal(object)

    def __init__(self, params: Mapping[str, StrategyParam] | None = None,
                 description: StrategyDescription | None = None,
                 config: StrategyConfig | dict | None = None, parent=None):
        super().__init__(parent)
        ui_file = QFile(str(Path(__file__).with_suffix('.ui')))
        if not ui_file.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError(f"Cannot open parameter form: {ui_file.errorString()}")
        try:
            self.ui = QUiLoader().load(ui_file, self)
        finally:
            ui_file.close()
        if self.ui is None:
            raise RuntimeError("Cannot load parameter form")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.ui)
        self._name = self.ui.findChild(QLabel, 'label_name')
        self._description = self.ui.findChild(QLabel, 'label_description')
        contents = self.ui.findChild(QWidget, 'scroll_parameters_contents')
        self._parameter_layout = contents.layout()
        self.parameter_widgets: dict[str, QWidget] = {}
        self.config: StrategyConfig | dict = {}
        self.parameters: dict = {}
        self.set_strategy(params or {}, description, config)

    def set_strategy(self, params: Mapping[str, StrategyParam],
                     description: StrategyDescription | None,
                     config: StrategyConfig | dict | None = None) -> None:
        """Replace the form contents and bind them to ``config``."""
        self._clear_parameters()
        self.config = config if config is not None else {}
        self.parameters = (self.config.parameters
                           if isinstance(self.config, StrategyConfig) else self.config)
        self._name.setText(description.name if description else '')
        self._description.setText(description.text_description if description else '')

        for key, param in params.items():
            value = self.parameters.setdefault(key, param.default)
            if param.value_type is bool:
                editor = self._bool_editor(key, param, value)
            elif param.value_type in (int, float):
                editor = self._number_editor(key, param, value)
            elif param.value_type is str:
                editor = self._string_editor(key, param, value)
            else:
                raise TypeError(f"Unsupported parameter type for {key!r}: {param.value_type!r}")
            editor.setObjectName(key)
            editor.setToolTip(param.description)
            self.parameter_widgets[key] = editor
            # The form's last item is a stretch spacer.
            self._parameter_layout.insertWidget(self._parameter_layout.count() - 1, editor)

    def _clear_parameters(self) -> None:
        for editor in self.parameter_widgets.values():
            # Deferred deletion must not allow an old editor to modify the new config.
            editor.blockSignals(True)
            for child in editor.findChildren(QObject):
                child.blockSignals(True)
            self._parameter_layout.removeWidget(editor)
            editor.setParent(None)
            editor.deleteLater()
        self.parameter_widgets.clear()

    def _set_value(self, key: str, value: object) -> None:
        if self.parameters.get(key) == value:
            return
        self.parameters[key] = value
        self.parameterChanged.emit(key, value)
        self.configChanged.emit(self.config)

    def _bool_editor(self, key: str, param: StrategyParam, value: object) -> BoolParameter:
        editor = BoolParameter(self)
        editor.ui.label_value.setText(param.name)
        editor.ui.check_value.setChecked(bool(value))
        editor.ui.check_value.toggled.connect(lambda checked: self._set_value(key, checked))
        return editor

    def _string_editor(self, key: str, param: StrategyParam, value: object) -> StringParameter:
        editor = StringParameter(self)
        editor.ui.label_value.setText(param.name)
        combo = editor.ui.combo_value
        if param.choices:
            for choice in param.choices:
                combo.addItem(str(choice), choice)
            index = combo.findData(value)
            if index < 0:
                raise ValueError(f"Invalid choice for {key!r}: {value!r}")
            combo.setCurrentIndex(index)
            combo.currentIndexChanged.connect(
                lambda _index: self._set_value(key, combo.currentData()))
        else:
            combo.setEditable(True)
            combo.setEditText(str(value))
            combo.editTextChanged.connect(lambda text: self._set_value(key, text))
        return editor

    def _number_editor(self, key: str, param: StrategyParam, value: object) -> NumParameter:
        editor = NumParameter(self)
        editor.ui.label_value.setText(param.name)
        number = float(value)
        infinite = math.isinf(number)
        if math.isnan(number):
            raise ValueError(f"NaN is not a supported value for {key!r}")
        finite_value = 0.0 if infinite else number
        minimum = float(param.min) if param.min is not None else min(0.0, finite_value)
        maximum = float(param.max) if param.max is not None else max(100.0, finite_value)
        # Keep existing values representable even when metadata is only a UI suggestion.
        minimum = min(minimum, finite_value)
        maximum = max(maximum, finite_value)
        step = float(param.step) if param.step is not None else (1.0 if param.value_type is int else 0.01)
        if not math.isfinite(minimum) or not math.isfinite(maximum) or not math.isfinite(step) or step <= 0:
            raise ValueError(f"Invalid numeric range for {key!r}")
        if minimum >= maximum:
            maximum = minimum + step
        with QSignalBlocker(editor):
            if maximum <= editor.minimum:
                editor.setMinimum(minimum)
                editor.setMaximum(maximum)
            else:
                editor.setMaximum(maximum)
                editor.setMinimum(minimum)
            editor.setStep(step)
            editor.setValue(finite_value)

        infinity_checkbox = None
        if infinite or isinstance(param.default, float) and math.isinf(param.default):
            infinity_checkbox = QCheckBox('∞', editor)
            infinity_checkbox.setToolTip('Use infinity')
            editor.ui.horizontalLayout.insertWidget(1, infinity_checkbox)
            infinity_checkbox.setChecked(infinite)
            editor.ui.edit_value.setEnabled(not infinite)
            editor.ui.slider_value.setEnabled(not infinite)

            infinity_value = number if infinite else param.default

            def toggle_infinity(checked: bool) -> None:
                editor.ui.edit_value.setEnabled(not checked)
                editor.ui.slider_value.setEnabled(not checked)
                self._set_value(key, infinity_value if checked else float(editor.getValue()))

            infinity_checkbox.toggled.connect(toggle_infinity)

        def changed(new_value: float) -> None:
            if infinity_checkbox is None or not infinity_checkbox.isChecked():
                self._set_value(key, int(round(new_value)) if param.value_type is int else float(new_value))

        editor.valueChanged.connect(changed)
        # Range changes may clamp or snap the current value without valueChanged.
        editor.rangeChanged.connect(lambda *_: changed(editor.getValue()))
        return editor
