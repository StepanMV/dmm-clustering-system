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
        self.assertIsNotNone(dialog.preview.axes)
        dialog.parameter_editor.name_edit.setText('Experiment')
        dialog.parameter_editor.parameter_widgets['n_samples'].setValue(90)
        dialog.next_button.click()
        self.assertEqual(dialog._index, 1)
        dialog.prev_button.click()
        self.assertEqual(dialog.parameter_editor.name_edit.text(), 'Experiment')
        self.assertEqual(dialog.parameter_editor.parameter_widgets['n_samples'].getValue(), 90)
        dialog.confirm_button.click()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        result = dialog.selected_config()
        self.assertEqual(result.name, 'Experiment')
        result.parameters['n_samples'] = 1
        self.assertEqual(dialog.selected_config().parameters['n_samples'], 90)

    def test_navigation_wraps_and_tracks_square(self):
        dialog = self.dialog
        dialog.prev_button.click()
        self.assertEqual(dialog._index, len(dialog._ids) - 1)
        dialog.next_button.click()
        self.assertEqual(dialog._index, 0)
        for width, height in ((1200, 500), (700, 900)):
            dialog.resize(width, height)
            self.app.processEvents()
            self.app.processEvents()
            view = dialog.preview.view.geometry()
            self.assertEqual(view.width(), view.height())
            self.assertLess(dialog.prev_button.mapTo(dialog, dialog.prev_button.rect().center()).x(),
                            dialog.preview.mapTo(dialog, dialog.preview.rect().center()).x())
            self.assertGreater(dialog.next_button.mapTo(dialog, dialog.next_button.rect().center()).x(),
                               dialog.preview.mapTo(dialog, dialog.preview.rect().center()).x())

    def test_preview_errors_and_cancel(self):
        with patch('src.ui.generator_selection.generator_selection.GenerationStrategiesManager.create',
                   side_effect=ValueError('invalid data')):
            self.dialog._update_preview()
        self.assertFalse(self.dialog.confirm_button.isEnabled())
        self.assertIn('invalid data', self.dialog.preview.toolTip())
        self.dialog.reject()
        self.assertIsNone(self.dialog.selected_config())

    def test_preview_uses_two_and_three_dimensions_with_axes(self):
        from matplotlib.figure import Figure
        from src.ui.generator_selection.preview import render_generation_preview
        from src.core.generation_strategy_manager import GenerationStrategiesManager
        for strategy_id, expected in (('make_circles', 'rectilinear'), ('make_dna', '3d')):
            with self.subTest(strategy_id=strategy_id):
                config = GenerationStrategiesManager.create_config(strategy_id)
                result = GenerationStrategiesManager.create(strategy_id).generate(config.parameters)
                figure = Figure()
                axes = render_generation_preview(result, figure)
                self.assertEqual(axes.name, expected)
                self.assertEqual(axes.get_xlabel(), 'X')
                self.assertEqual(axes.get_ylabel(), 'Y')
                self.assertEqual(len(axes.collections), 2)
                self.assertNotEqual(tuple(axes.collections[0].get_facecolors()[0]),
                                    tuple(axes.collections[1].get_facecolors()[0]))
                if expected == '3d':
                    self.assertEqual(axes.get_zlabel(), 'Z')
                    self.assertEqual(len(axes.lines), 2)
                self.assertFalse(render_generation_preview(result, figure, thumbnail=True).axison)

    def test_legacy_dna_edit_preserves_noise(self):
        from src.core.generation_strategy_manager import GenerationStrategiesManager
        config = GenerationStrategiesManager.create_config('make_dna')
        del config.parameters['noise']
        del config.parameters['random_state']
        config.name = 'Legacy DNA'
        dialog = GeneratorSelection(initial_config=config)
        self.assertEqual(dialog.parameter_editor.parameters['noise'], 0.0)
        dialog.accept()
        self.assertEqual(dialog.selected_config().parameters['noise'], 0.0)
        self.assertNotIn('noise', config.parameters)
        dialog.close()

    def test_preview_limit_does_not_change_config(self):
        dialog = self.dialog
        config = dialog._configs[dialog._ids[dialog._index]]
        config.parameters['n_samples'] = dialog.PREVIEW_SAMPLE_LIMIT + 1
        dialog._update_preview()
        self.assertEqual(config.parameters['n_samples'], dialog.PREVIEW_SAMPLE_LIMIT + 1)
        self.assertIn('limited', dialog.preview.toolTip())

    def test_edit_preserves_original(self):
        from src.core.generation_strategy_manager import GenerationStrategiesManager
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
