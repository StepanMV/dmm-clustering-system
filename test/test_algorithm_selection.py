"""Offscreen checks for the algorithm-selection dialog."""

import os
import unittest
from dataclasses import replace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtCore import Qt, QRect
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication, QDialog, QProxyStyle, QStyle, QStyleOptionViewItem

from src.ui.algorithm_selection.algorithm_selection import AlgorithmSelection, _ID_ROLE
from src.core.algorithm_strategy_manager import AlgorithmStrategiesManager


class AlgorithmSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.dialog = AlgorithmSelection()
        self.dialog.show()
        self.app.processEvents()

    def tearDown(self):
        self.dialog.close()
        self.app.processEvents()

    def select(self, strategy_id):
        for row in range(self.dialog.proxy_model.rowCount()):
            index = self.dialog.proxy_model.index(row, 0)
            if index.data(_ID_ROLE) == strategy_id:
                self.dialog.table.selectRow(row)
                self.dialog.table.setCurrentIndex(index)
                self.app.processEvents()
                return
        self.fail(f'{strategy_id} is not visible')

    def test_window_flags_and_full_panel_splitter(self):
        dialog = self.dialog
        self.assertTrue(dialog.windowFlags() & Qt.WindowType.WindowMaximizeButtonHint)
        self.assertEqual(dialog.splitter.count(), 2)
        self.assertIs(dialog.splitter.widget(0), dialog.parameter_editor)
        self.assertIs(dialog.splitter.widget(1), dialog.ui)
        self.assertIs(dialog.table.parentWidget(), dialog.ui)
        self.select('kmeans_sk')
        self.assertFalse(dialog.parameter_editor.isHidden())
        left, right = dialog.splitter.sizes()
        expected = min(round(dialog.screen().availableGeometry().width() * 0.2), (left + right) // 2)
        self.assertGreaterEqual(left, expected - 10)
        dialog.splitter.setSizes([400, 600])
        self.app.processEvents()
        adjusted = dialog.splitter.sizes()
        self.select('dbscan_sk')
        self.assertEqual(dialog.splitter.sizes(), adjusted)
        dialog.showMaximized()
        self.app.processEvents()
        self.assertTrue(dialog.isMaximized())

    def test_selection_preserves_edits_and_returns_snapshot(self):
        dialog = self.dialog
        self.assertEqual(dialog.proxy_model.rowCount(), len(AlgorithmStrategiesManager.available()))
        self.assertFalse(dialog.confirm_button.isEnabled())
        self.select('kmeans_sk')
        dialog.parameter_editor.parameter_widgets['n_clusters'].setValue(7)
        self.select('dbscan_sk')
        self.select('kmeans_sk')
        self.assertEqual(dialog.parameter_editor.parameter_widgets['n_clusters'].getValue(), 7)
        dialog.table.sortByColumn(2, Qt.SortOrder.DescendingOrder)
        dialog.search.setText('kmeans_sk')
        self.select('kmeans_sk')
        dialog.confirm_button.click()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        config = dialog.selected_config()
        self.assertEqual(config.strategy_id, 'kmeans_sk')
        self.assertEqual(config.parameters['n_clusters'], 7)
        config.parameters['n_clusters'] = 1
        self.assertEqual(dialog.selected_config().parameters['n_clusters'], 7)

    def test_configuration_names(self):
        base = AlgorithmStrategiesManager.get_description('kmeans_sk').name
        self.dialog.close()
        self.dialog = AlgorithmSelection(existing_names={base, f'{base}-1'})
        self.dialog.show()
        self.app.processEvents()
        self.select('kmeans_sk')
        edit = self.dialog.parameter_editor.name_edit
        self.assertEqual(edit.text(), f'{base}-2')
        edit.setText('My experiment')
        self.select('dbscan_sk')
        self.select('kmeans_sk')
        self.assertEqual(edit.text(), 'My experiment')
        self.dialog.accept()
        self.assertEqual(self.dialog.selected_config().name, 'My experiment')

    def test_edit_existing_configuration(self):
        from src.core.algorithm_strategy_manager import AlgorithmStrategyConfig
        initial = AlgorithmStrategyConfig('kmeans_sk', {'n_clusters': 7}, 'Original')
        dialog = AlgorithmSelection(initial_config=initial)
        self.assertEqual(dialog.parameter_editor.name_edit.text(), 'Original')
        self.assertEqual(dialog.parameter_editor.parameter_widgets['n_clusters'].getValue(), 7)
        dialog.parameter_editor.name_edit.setText('Changed')
        dialog.accept()
        self.assertEqual(dialog.selected_config().name, 'Changed')
        self.assertEqual(initial.name, 'Original')
        dialog.close()

    def test_filter_hides_selection_and_cancel_returns_none(self):
        self.select('kmeans_sk')
        self.dialog.search.setText('no matching algorithm')
        self.app.processEvents()
        self.assertEqual(self.dialog.proxy_model.rowCount(), 0)
        self.assertFalse(self.dialog.confirm_button.isEnabled())
        self.assertTrue(self.dialog.parameter_editor.isHidden())
        self.dialog.reject()
        self.assertIsNone(self.dialog.selected_config())

    def test_boolean_delegate_paints_indicator_at_cell_center(self):
        class RecordingStyle(QProxyStyle):
            def __init__(self):
                super().__init__()
                self.indicators = []

            def drawPrimitive(self, element, option, painter, widget=None):
                if element == QStyle.PrimitiveElement.PE_IndicatorCheckBox:
                    self.indicators.append(QRect(option.rect))
                return super().drawPrimitive(element, option, painter, widget)

        table = self.dialog.table
        style = RecordingStyle()
        style.setParent(table)
        table.setStyle(style)
        image = QImage(260, 100, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.white)
        painter = QPainter(image)
        try:
            for column in range(3, 10):
                delegate = table.itemDelegateForColumn(column)
                self.assertIs(delegate, self.dialog._checkbox_delegate)
                for width in (50, 151, 220):
                    option = QStyleOptionViewItem()
                    option.widget = table
                    option.rect = QRect(10, 10, width, 37)
                    option.state = QStyle.StateFlag.State_Enabled | QStyle.StateFlag.State_Selected
                    delegate.paint(painter, option, self.dialog.proxy_model.index(0, column))
                    indicator = style.indicators[-1]
                    self.assertLessEqual(abs(indicator.center().x() - option.rect.center().x()), 1)
                    self.assertLessEqual(abs(indicator.center().y() - option.rect.center().y()), 1)
                    self.assertTrue(option.rect.contains(indicator))
        finally:
            painter.end()

    def test_feature_booleans_and_unknown_values(self):
        strategy = AlgorithmStrategiesManager.available()['kmeans_sk']
        original = strategy.description
        try:
            strategy.description = replace(
                original,
                features=replace(original.features, large_dataset=True, high_dimensional=False, stream_data=None),
            )
            model = self.dialog.model
            row = next(row for row in range(model.rowCount())
                       if model.index(row, 0).data(_ID_ROLE) == 'kmeans_sk')
            for column, expected in ((3, Qt.CheckState.Checked), (4, Qt.CheckState.Unchecked)):
                index = model.index(row, column)
                self.assertEqual(index.data(Qt.ItemDataRole.CheckStateRole), expected)
                self.assertEqual(index.data(Qt.ItemDataRole.DisplayRole), '')
            self.assertEqual(model.index(row, 5).data(Qt.ItemDataRole.DisplayRole), '—')
        finally:
            strategy.description = original


if __name__ == '__main__':
    unittest.main()
