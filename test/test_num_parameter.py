"""Tests for numeric parameter input and infinity handling."""
import math
import os
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from src.core.algorithm_strategy_manager import AlgorithmStrategyParam
from src.widgets.strategy_parameters.strategy_parameters import StrategyParameters
from src.widgets.num_parameter.num_parameter import NumParameter


class NumParameterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_integer_and_float_input(self):
        widget = NumParameter()
        widget.show()
        widget.setIntegerMode(True)
        for edit in widget.editors:
            edit.clear()
            QTest.keyClicks(edit, '1.5')
            self.assertEqual(edit.text(), '15')
        widget.setIntegerMode(False)
        edit = widget.ui.value_edit
        edit.clear()
        QTest.keyClicks(edit, '1.5')
        self.assertEqual(edit.text(), '1.5')
        widget.close()

    def test_infinity_preserves_value_and_updates_config(self):
        param = AlgorithmStrategyParam('Limit', float, math.inf, min=0, max=10, step=1)
        config = {'limit': math.inf}
        form = StrategyParameters({'limit': param}, config=config)
        form.show()
        editor = form.parameter_widgets['limit']
        self.assertTrue(editor.isInfinite())
        self.assertFalse(editor.ui.value_edit.isEnabled())
        self.assertFalse(editor.ui.value_slider.isEnabled())
        editor.setInfinite(False)
        editor.setValue(4)
        editor.setInfinite(True)
        self.assertEqual(config['limit'], math.inf)
        editor.setInfinite(False)
        self.assertEqual(config['limit'], 4.0)
        self.assertTrue(editor.ui.value_edit.isEnabled())
        editor.setInfinityEnabled(False)
        self.assertTrue(editor.ui.infinity_checkbox.isHidden())
        form.close()

    def test_parameter_controls_stay_compact_when_resized(self):
        params = {
            'count': AlgorithmStrategyParam('Count', int, 2, min=0, max=10, step=1),
            'enabled': AlgorithmStrategyParam('Enabled', bool, True),
        }
        form = StrategyParameters(params)
        form.resize(500, 400)
        form.show()
        self.app.processEvents()
        heights = {key: widget.height() for key, widget in form.parameter_widgets.items()}
        form.resize(500, 900)
        self.app.processEvents()
        self.assertEqual(heights, {key: widget.height() for key, widget in form.parameter_widgets.items()})
        layout = form._parameter_layout
        self.assertGreater(layout.itemAt(layout.count() - 1).geometry().height(), 100)
        form.close()

    def test_negative_infinity(self):
        widget = NumParameter()
        widget.setValue(2)
        widget.setInfinityEnabled(True, -math.inf)
        widget.setInfinite(True)
        self.assertEqual(widget.getValue(), -math.inf)
        widget.setInfinite(False)
        self.assertEqual(widget.getValue(), 2)
        widget.close()


if __name__ == '__main__':
    unittest.main()
