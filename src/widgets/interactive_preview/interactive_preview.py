"""Square interactive Matplotlib preview with export and reset controls."""
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QDialog, QToolButton, QVBoxLayout
from src.ui.generator_selection.preview import render_generation_preview
from src.widgets.square_graphics_view.square_graphics_view import SquareGraphicsView


class InteractivePreview(SquareGraphicsView):
    def __init__(self, parent=None):
        self.figure = Figure(figsize=(5, 5), dpi=100)
        super().__init__(parent, view_factory=lambda parent: FigureCanvasQTAgg(self.figure))
        self.view.setParent(self)
        self.view.show()
        self.axes = None
        self._initial = None
        self._pan = None
        self._fullscreen_dialog = None
        self._fullscreen_origin = None
        self.fullscreen_button = QToolButton(self)
        self.fullscreen_button.setIcon(QIcon(':/icons/fullscreen.png'))
        self.fullscreen_button.setToolTip('Show full screen')
        self.fullscreen_button.setAccessibleName('Show full screen')
        self.fullscreen_button.setFixedSize(self.BUTTON_SIZE, self.BUTTON_SIZE)
        self.fullscreen_button.setStyleSheet(self.copy_button.styleSheet())
        self.fullscreen_button.clicked.connect(self.toggle_fullscreen)
        self.reset_button = QToolButton(self)
        self.reset_button.setIcon(QIcon(':/icons/home.png'))
        self.reset_button.setToolTip('Reset view')
        self.reset_button.setAccessibleName('Reset view')
        self.reset_button.setFixedSize(self.BUTTON_SIZE, self.BUTTON_SIZE)
        self.reset_button.setStyleSheet(self.copy_button.styleSheet())
        self.reset_button.clicked.connect(self.reset_view)
        self.view.mpl_connect('scroll_event', self._scroll)
        self.view.mpl_connect('button_press_event', self._press)
        self.view.mpl_connect('motion_notify_event', self._move)
        self.view.mpl_connect('button_release_event', self._release)
        self._arrange()

    def _arrange(self):
        super()._arrange()
        if hasattr(self, 'reset_button'):
            rect = self.view.geometry()
            self.reset_button.move(rect.x() + self.BUTTON_MARGIN, rect.y() + self.BUTTON_MARGIN)
            self.reset_button.raise_()
            self.fullscreen_button.move(rect.x() + self.BUTTON_MARGIN + self.BUTTON_SIZE + self.BUTTON_GAP,
                                        rect.y() + self.BUTTON_MARGIN)
            self.fullscreen_button.raise_()
            self.save_button.raise_()
            self.copy_button.raise_()

    def toggle_fullscreen(self):
        """Move this preview into a temporary full-screen window."""
        if self._fullscreen_dialog is not None:
            self._fullscreen_dialog.close()
            return

        parent = self.parentWidget()
        layout = parent.layout() if parent is not None else None
        index = layout.indexOf(self) if layout is not None else -1
        if layout is not None:
            layout.removeWidget(self)
        self._fullscreen_origin = (parent, layout, index)
        if parent is not None:
            parent.destroyed.connect(self._close_fullscreen_for_destroyed_origin)

        # A child of the active modal editor can be raised above that editor.
        owner = QApplication.activeModalWidget() or self.window()
        self._fullscreen_owner = owner if owner is not self else None
        self._fullscreen_origin_window = parent.window() if parent is not None else None
        for watched in {self._fullscreen_owner, self._fullscreen_origin_window} - {None}:
            watched.installEventFilter(self)
        dialog = QDialog(self._fullscreen_owner)
        dialog.setWindowTitle('Interactive preview')
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog_layout = QVBoxLayout(dialog)
        dialog_layout.setContentsMargins(0, 0, 0, 0)
        self.setParent(dialog)
        dialog_layout.addWidget(self)
        self._fullscreen_dialog = dialog
        dialog.finished.connect(self._restore_from_fullscreen)
        self.fullscreen_button.setIcon(QIcon(':/icons/fullscreen_exit.png'))
        self.fullscreen_button.setToolTip('Exit full screen')
        self.fullscreen_button.setAccessibleName('Exit full screen')
        dialog.showFullScreen()
        dialog.raise_()
        dialog.activateWindow()

    def eventFilter(self, watched, event):
        if (self._fullscreen_dialog is not None
                and watched in (getattr(self, '_fullscreen_owner', None),
                                getattr(self, '_fullscreen_origin_window', None))
                and event.type() in (QEvent.Type.Close, QEvent.Type.Hide)):
            self._fullscreen_dialog.close()
        return super().eventFilter(watched, event)

    def _close_fullscreen_for_destroyed_origin(self):
        """Discard a stale return target if its hosting card/window is closed."""
        self._fullscreen_origin = None
        if self._fullscreen_dialog is not None:
            self._fullscreen_dialog.close()

    def _restore_from_fullscreen(self, _result=0):
        dialog = self._fullscreen_dialog
        origin = self._fullscreen_origin
        self._fullscreen_dialog = None
        self._fullscreen_origin = None
        self.fullscreen_button.setIcon(QIcon(':/icons/fullscreen.png'))
        self.fullscreen_button.setToolTip('Show full screen')
        self.fullscreen_button.setAccessibleName('Show full screen')
        from shiboken6 import isValid
        for watched in {getattr(self, '_fullscreen_owner', None),
                        getattr(self, '_fullscreen_origin_window', None)} - {None}:
            if isValid(watched):
                watched.removeEventFilter(self)
        if dialog is None:
            return
        if origin is None:
            dialog.deleteLater()
            return
        parent, layout, index = origin
        if parent is not None:
            try:
                parent.destroyed.disconnect(self._close_fullscreen_for_destroyed_origin)
            except (RuntimeError, TypeError):
                pass
        dialog.layout().removeWidget(self)
        self.setParent(parent)
        if layout is not None:
            layout.insertWidget(index, self)
        self.show()
        self.updateGeometry()
        self._arrange()
        dialog.deleteLater()

    def set_result(self, result):
        self.axes = render_generation_preview(result, self.figure)
        self.view.draw()
        self._initial = (self.axes.get_xlim(), self.axes.get_ylim(),
                         self.axes.get_zlim() if self.axes.name == '3d' else None,
                         self.axes.elev if self.axes.name == '3d' else None,
                         self.axes.azim if self.axes.name == '3d' else None)
        self._pan = None

    def clear(self):
        self.figure.clear()
        self.axes = None
        self._initial = None
        self.view.draw_idle()

    def reset_view(self):
        if not self.axes or not self._initial:
            return
        x, y, z, elev, azim = self._initial
        self.axes.set_xlim(x)
        self.axes.set_ylim(y)
        if z is not None:
            self.axes.set_zlim(z)
            self.axes.view_init(elev=elev, azim=azim)
        self.view.draw_idle()

    def _scroll(self, event):
        if event.inaxes is not self.axes or not self.axes:
            return
        scale = 1 / 1.2 if event.step > 0 else 1.2
        if self.axes.name == '3d':
            for getter, setter in ((self.axes.get_xlim, self.axes.set_xlim),
                                   (self.axes.get_ylim, self.axes.set_ylim),
                                   (self.axes.get_zlim, self.axes.set_zlim)):
                low, high = getter()
                center = (low + high) / 2
                setter(center + (low - center) * scale, center + (high - center) * scale)
        elif event.xdata is not None and event.ydata is not None:
            for getter, setter, center in ((self.axes.get_xlim, self.axes.set_xlim, event.xdata),
                                            (self.axes.get_ylim, self.axes.set_ylim, event.ydata)):
                low, high = getter()
                setter(center + (low - center) * scale, center + (high - center) * scale)
        self.view.draw_idle()

    def _press(self, event):
        if self.axes and self.axes.name != '3d' and event.inaxes is self.axes and event.button == 1:
            self._pan = (event.x, event.y, self.axes.get_xlim(), self.axes.get_ylim())

    def _move(self, event):
        if self._pan is None or not self.axes:
            return
        x, y, xlim, ylim = self._pan
        dx = (event.x - x) * (xlim[1] - xlim[0]) / self.axes.bbox.width
        dy = (event.y - y) * (ylim[1] - ylim[0]) / self.axes.bbox.height
        self.axes.set_xlim(xlim[0] - dx, xlim[1] - dx)
        self.axes.set_ylim(ylim[0] - dy, ylim[1] - dy)
        self.view.draw_idle()

    def _release(self, event):
        self._pan = None

    def image(self):
        return self.view.grab()
