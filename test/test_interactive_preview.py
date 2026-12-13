"""Interactive preview and thumbnail regression tests."""
import os
import unittest
from types import SimpleNamespace
import numpy as np
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from matplotlib.backend_bases import MouseEvent
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
from src.core.generation_strategy_manager import GenerationResult
from src.widgets.interactive_preview.interactive_preview import InteractivePreview


class InteractivePreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.widget = InteractivePreview()
        self.widget.resize(400, 400)
        self.widget.show()
        self.app.processEvents()

    def tearDown(self):
        self.widget.close()
        self.app.processEvents()

    def test_pan_zoom_and_reset(self):
        widget = self.widget
        widget.set_result(GenerationResult(np.array([[0., 0.], [1., 1.]]), [0, 1]))
        axes = widget.axes
        original = axes.get_xlim(), axes.get_ylim()
        widget._scroll(SimpleNamespace(inaxes=axes, step=1, xdata=.2, ydata=.3))
        self.assertLess(np.ptp(axes.get_xlim()), np.ptp(original[0]))
        widget._press(SimpleNamespace(inaxes=axes, button=1, x=100, y=100))
        widget._move(SimpleNamespace(x=120, y=110))
        widget._release(None)
        widget.reset_view()
        np.testing.assert_allclose(axes.get_xlim(), original[0])
        np.testing.assert_allclose(axes.get_ylim(), original[1])

    def test_3d_rotation_zoom_and_reset(self):
        widget = self.widget
        widget.set_result(GenerationResult(np.array([[0., 0., 0.], [1., 1., 1.]]), [0, 1]))
        axes = widget.axes
        initial = axes.azim, axes.elev, axes.get_xlim(), axes.get_ylim(), axes.get_zlim()
        cx = (axes.bbox.x0 + axes.bbox.x1) / 2
        cy = (axes.bbox.y0 + axes.bbox.y1) / 2
        for name, x, y in [('button_press_event', cx, cy), ('motion_notify_event', cx+30, cy+20), ('button_release_event', cx+30, cy+20)]:
            widget.view.callbacks.process(name, MouseEvent(name, widget.view, x, y, button=1))
        self.assertNotEqual((axes.azim, axes.elev), initial[:2])
        widget._scroll(SimpleNamespace(inaxes=axes, step=1))
        for before, after in zip(initial[2:], (axes.get_xlim(), axes.get_ylim(), axes.get_zlim())):
            self.assertLess(np.ptp(after), np.ptp(before))
        widget.reset_view()
        self.assertEqual((axes.azim, axes.elev), initial[:2])
        for before, after in zip(initial[2:], (axes.get_xlim(), axes.get_ylim(), axes.get_zlim())):
            np.testing.assert_allclose(after, before)

    def test_fullscreen_keeps_the_interactive_canvas(self):
        widget = self.widget
        widget.set_result(GenerationResult(np.array([[0., 0.], [1., 1.]]), [0, 1]))
        original_parent = widget.parentWidget()
        widget.fullscreen_button.click()
        self.app.processEvents()
        dialog = widget._fullscreen_dialog
        self.assertIsNotNone(dialog)
        self.assertIs(widget.parentWidget(), dialog)
        self.assertTrue(dialog.isFullScreen())
        self.assertIsNotNone(widget.axes)
        widget.fullscreen_button.click()
        self.app.processEvents()
        self.assertIsNone(widget._fullscreen_dialog)
        self.assertIs(widget.parentWidget(), original_parent)

    def test_fullscreen_restores_to_a_layout_host_and_closes_with_it(self):
        host = QWidget()
        host_layout = QVBoxLayout(host)
        preview = InteractivePreview(host)
        host_layout.addWidget(preview)
        host.resize(400, 400)
        host.show()
        preview.set_result(GenerationResult(np.array([[0., 0.], [1., 1.]]), [0, 1]))
        self.app.processEvents()
        preview.fullscreen_button.click()
        self.app.processEvents()
        preview.fullscreen_button.click()
        self.app.processEvents()
        self.assertIs(preview.parentWidget(), host)
        self.assertEqual(host_layout.indexOf(preview), 0)
        self.assertGreater(preview.fullscreen_button.x(), preview.reset_button.x())
        preview.fullscreen_button.click()
        self.app.processEvents()
        host.deleteLater()
        self.app.processEvents()
        self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
        self.assertIsNone(preview._fullscreen_origin)
        preview._fullscreen_dialog = None

    def test_fullscreen_is_owned_by_modal_editor_and_closes_with_it(self):
        from PySide6.QtWidgets import QDialog
        editor = QDialog()
        editor.setModal(True)
        layout = QVBoxLayout(editor)
        preview = InteractivePreview(editor)
        layout.addWidget(preview)
        editor.show()
        self.app.processEvents()
        preview.toggle_fullscreen()
        self.app.processEvents()
        dialog = preview._fullscreen_dialog
        self.assertIs(dialog.parentWidget(), editor)
        self.assertTrue(dialog.isVisible())
        self.assertFalse(dialog.isMinimized())
        self.assertEqual(preview.fullscreen_button.toolTip(), 'Выйти из полноэкранного режима')
        self.assertFalse(preview.fullscreen_button.icon().isNull())
        editor.reject()
        self.app.processEvents()
        from shiboken6 import isValid
        self.assertTrue(not isValid(dialog) or not dialog.isVisible())
        self.assertIsNone(preview._fullscreen_dialog)
        self.assertIs(preview.parentWidget(), editor)
        self.assertEqual(preview.fullscreen_button.toolTip(), 'Открыть на весь экран')
        editor.deleteLater()

    def test_fullscreen_closes_when_host_window_closes_without_destruction(self):
        host = QWidget()
        layout = QVBoxLayout(host)
        preview = InteractivePreview(host)
        layout.addWidget(preview)
        host.show()
        self.app.processEvents()
        preview.toggle_fullscreen()
        self.app.processEvents()
        dialog = preview._fullscreen_dialog
        host.close()
        from shiboken6 import isValid
        self.assertTrue(not isValid(dialog) or not dialog.isVisible())
        self.assertIsNone(preview._fullscreen_dialog)
        host.deleteLater()

    def test_noise_is_gray_and_does_not_shift_cluster_colors(self):
        from matplotlib.colors import to_rgba
        from src.ui.generator_selection.preview import OTHER_COLOR, PALETTE
        widget = self.widget
        widget.set_result(GenerationResult(np.array([[0., 0.], [1., 1.], [2., 2.]]),
                                           np.array([-1, 0, 1])))
        for collection, color in zip(widget.axes.collections, (OTHER_COLOR, *PALETTE[:2])):
            np.testing.assert_allclose(collection.get_facecolors()[0][:3], to_rgba(color)[:3])

    def test_icon_resources_and_export(self):
        self.assertFalse(self.widget.reset_button.icon().isNull())
        self.assertFalse(self.widget.copy_button.icon().isNull())
        self.assertFalse(self.widget.save_button.icon().isNull())
        self.assertFalse(self.widget.fullscreen_button.icon().isNull())
        self.widget.set_result(GenerationResult(np.array([[0., 0.], [1., 1.]])))
        self.assertFalse(self.widget.image().isNull())
