"""Offscreen generator selection and preview integration tests."""
import os
import unittest
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication, QDialog
from src.ui.generator_selection.generator_selection import GeneratorSelection
from src.widgets.square_graphics_view.square_graphics_view import SquareGraphicsView


class GeneratorSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.dialog = GeneratorSelection(existing_names={'Blobs'})
        self.dialog.show()
        self.app.processEvents()

    def tearDown(self):
        self.dialog.close()
        self.app.processEvents()

    def test_promoted_view_navigation_and_snapshots(self):
        dialog = self.dialog
        self.assertIsInstance(dialog.preview, SquareGraphicsView)
        self.assertEqual(dialog.parameter_editor.name_edit.text(), 'Blobs-1')
        self.assertTrue(dialog.scene.items())
        dialog.parameter_editor.name_edit.setText('Experiment')
        dialog.parameter_editor.parameter_widgets['n_samples'].setValue(90)
        dialog.next_button.click()
        self.assertEqual(dialog.position_label.text(), '2 / 5')
        dialog.prev_button.click()
        self.assertEqual(dialog.parameter_editor.name_edit.text(), 'Experiment')
        self.assertEqual(dialog.parameter_editor.parameter_widgets['n_samples'].getValue(), 90)
        dialog.confirm_button.click()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        result = dialog.selected_config()
        self.assertEqual(result.name, 'Experiment')
        result.parameters['n_samples'] = 1
        self.assertEqual(dialog.selected_config().parameters['n_samples'], 90)

    def test_preview_errors_and_cancel(self):
        with patch('src.ui.generator_selection.generator_selection.GenerationStrategiesManager.create',
                   side_effect=ValueError('invalid data')):
            self.dialog._update_preview()
        self.assertFalse(self.dialog.confirm_button.isEnabled())
        self.assertIn('invalid data', self.dialog.status_label.text())
        self.dialog.reject()
        self.assertIsNone(self.dialog.selected_config())

    def test_edit_preserves_original(self):
        from src.util.generation_strategy_manager import GenerationStrategiesManager
        original = GenerationStrategiesManager.create_config('make_moons')
        original.name = 'Original'
        dialog = GeneratorSelection(initial_config=original)
        self.assertFalse(dialog.prev_button.isEnabled())
        self.assertFalse(dialog.next_button.isEnabled())
        dialog.parameter_editor.name_edit.setText('Changed')
        dialog.accept()
        self.assertEqual(dialog.selected_config().name, 'Changed')
        self.assertEqual(original.name, 'Original')
        dialog.close()


if __name__ == '__main__':
    unittest.main()
