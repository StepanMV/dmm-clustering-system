"""Editor for a strategy description and its mutable configuration."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

from PySide6.QtCore import QFile, QIODevice, QObject, QSignalBlocker, Signal
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QLabel, QLineEdit, QVBoxLayout, QWidget

from src.util.algorithm_strategy_manager import AlgorithmStrategyConfig, AlgorithmStrategyDescription, AlgorithmStrategyParam
from src.util.generation_strategy_manager import GenerationStrategyConfig
from src.widgets.bool_parameter.bool_parameter import BoolParameter
from src.widgets.num_parameter.num_parameter import NumParameter
from src.widgets.string_parameter.string_parameter import StringParameter


class StrategyParameters(QWidget):
    """Display parameters and write edits into the supplied configuration.

    ``config`` may be a AlgorithmStrategyConfig or its mutable parameters dictionary.
    Call :meth:`set_strategy` to reuse the widget for another strategy. Numeric
    bounds describe the initial slider range, not algorithm validation rules.
    """

    parameterChanged = Signal(str, object)
    configChanged = Signal(object)

    def __init__(self, params: Mapping[str, AlgorithmStrategyParam] | None = None,
                 description: AlgorithmStrategyDescription | None = None,
                 config: AlgorithmStrategyConfig | dict | None = None, parent=None):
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
        self._name = self.ui.findChild(QLabel, 'label_strategy_name')
        self._description = self.ui.findChild(QLabel, 'label_description')
        self.name_edit = self.ui.findChild(QLineEdit, 'edit_config_name')
        self.name_edit.textChanged.connect(self._name_changed)
        contents = self.ui.findChild(QWidget, 'scroll_parameters_contents')
        self._parameter_layout = contents.layout()
        self.parameter_widgets: dict[str, QWidget] = {}
        self.config: AlgorithmStrategyConfig | dict = {}
        self.parameters: dict = {}
        self.set_strategy(params or {}, description, config)

    def set_strategy(self, params: Mapping[str, AlgorithmStrategyParam],
                     description: AlgorithmStrategyDescription | None,
                     config: AlgorithmStrategyConfig | dict | None = None) -> None:
        """Replace the form contents and bind them to ``config``."""
        self._clear_parameters()
        self.config = config if config is not None else {}
        self.parameters = (self.config.parameters
                           if isinstance(self.config, (AlgorithmStrategyConfig, GenerationStrategyConfig)) else self.config)
        self._name.setText(description.name if description else '')
        self._description.setText(description.text_description if description else '')
        with QSignalBlocker(self.name_edit):
            self.name_edit.setText(self.config.name if isinstance(self.config, (AlgorithmStrategyConfig, GenerationStrategyConfig)) else '')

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

    def _name_changed(self, name: str) -> None:
        if isinstance(self.config, (AlgorithmStrategyConfig, GenerationStrategyConfig)):
            self.config.name = name
            self.configChanged.emit(self.config)

    def _set_value(self, key: str, value: object) -> None:
        if self.parameters.get(key) == value:
            return
        self.parameters[key] = value
        self.parameterChanged.emit(key, value)
        self.configChanged.emit(self.config)

    def _bool_editor(self, key: str, param: AlgorithmStrategyParam, value: object) -> BoolParameter:
        editor = BoolParameter(self)
        editor.ui.label_value.setText(param.name)
        editor.ui.check_value.setChecked(bool(value))
        editor.ui.check_value.toggled.connect(lambda checked: self._set_value(key, checked))
        return editor

    def _string_editor(self, key: str, param: AlgorithmStrategyParam, value: object) -> StringParameter:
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

    def _number_editor(self, key: str, param: AlgorithmStrategyParam, value: object) -> NumParameter:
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
            editor.setIntegerMode(param.value_type is int)
            if maximum <= editor.minimum:
                editor.setMinimum(minimum)
                editor.setMaximum(maximum)
            else:
                editor.setMaximum(maximum)
                editor.setMinimum(minimum)
            editor.setStep(step)
            editor.setValue(finite_value)

        allow_infinity = infinite or isinstance(param.default, float) and math.isinf(param.default)
        if allow_infinity:
            editor.setInfinityEnabled(True, number if infinite else param.default)
            if infinite:
                editor.setInfinite(True)

        def changed(new_value: float) -> None:
            self._set_value(key, int(round(new_value)) if param.value_type is int else float(new_value))

        editor.valueChanged.connect(changed)
        # Range changes may clamp or snap the current value without valueChanged.
        editor.rangeChanged.connect(lambda *_: changed(editor.getValue()))
        return editor
