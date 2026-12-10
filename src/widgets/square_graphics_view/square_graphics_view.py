"""Square graphics view with unobtrusive image export controls."""
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QPainterPath, QPixmap, QRegion
import resources.icons_resource
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QGraphicsView, QMessageBox, QSizePolicy,
    QToolButton, QWidget,
)


class SquareGraphicsView(QWidget):
    """Display a scene in a centered square with save and copy buttons.

    Set a scene using ``view.setScene(scene)``. Export captures the visible
    viewport, including its current zoom and scroll position, but not buttons.
    """

    BUTTON_SIZE = 28
    BUTTON_MARGIN = 6
    BUTTON_GAP = 4

    def __init__(self, parent=None, *, view_factory=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.view = view_factory(self) if view_factory else QGraphicsView(self)
        self.view.setObjectName('graphics_view')
        self.view.setStyleSheet('QGraphicsView { border: 1px solid #d3d8de; border-radius: 12px; background: white; }')
        self.save_button = QToolButton(self)
        self.save_button.setObjectName('button_save')
        self.save_button.setIcon(QIcon(':/icons/download.png'))
        self.save_button.setToolTip('Save image')
        self.save_button.setAccessibleName('Save image')
        self.copy_button = QToolButton(self)
        self.copy_button.setObjectName('button_copy')
        self.copy_button.setIcon(QIcon(':/icons/copy.png'))
        self.copy_button.setToolTip('Copy image to clipboard')
        self.copy_button.setAccessibleName('Copy image to clipboard')
        for button in (self.save_button, self.copy_button):
            button.setFixedSize(self.BUTTON_SIZE, self.BUTTON_SIZE)
            button.setStyleSheet('QToolButton { background: rgba(255,255,255,225); border: 1px solid #d4d8dc; '
                                 'border-radius: 7px; } QToolButton:hover { background: #dcecff; border-color: #5794d8; } '
                                 'QToolButton:pressed { background: #accff3; } '
                                 'QToolButton:disabled { background: #e4e4e4; border-color: #cccccc; } ')
            button.raise_()
        self.save_button.clicked.connect(self.save_image)
        self.copy_button.clicked.connect(self.copy_image)
        self._arrange()

    def sizeHint(self):
        return QSize(320, 320)

    def minimumSizeHint(self):
        side = 2 * self.BUTTON_SIZE + 3 * self.BUTTON_MARGIN
        return QSize(side, side)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._arrange()

    def _arrange(self):
        side = min(self.width(), self.height())
        x = (self.width() - side) // 2
        y = (self.height() - side) // 2
        self.view.setGeometry(x, y, side, side)
        path = QPainterPath()
        from PySide6.QtCore import QRectF
        path.addRoundedRect(QRectF(0, 0, side, side), 12, 12)
        self.view.setMask(QRegion(path.toFillPolygon().toPolygon()))
        right = x + side - self.BUTTON_MARGIN
        self.copy_button.move(right - self.BUTTON_SIZE, y + self.BUTTON_MARGIN)
        self.save_button.move(right - 2 * self.BUTTON_SIZE - self.BUTTON_GAP,
                              y + self.BUTTON_MARGIN)

    def image(self) -> QPixmap:
        """Capture the visible view without its surrounding controls."""
        return self.view.viewport().grab()

    def copy_image(self):
        QApplication.clipboard().setPixmap(self.image())

    def save_image(self):
        path, selected_filter = QFileDialog.getSaveFileName(
            self, 'Save image', '', 'PNG image (*.png);;JPEG image (*.jpg *.jpeg);;BMP image (*.bmp)')
        if not path:
            return
        if not Path(path).suffix:
            suffix = '.jpg' if selected_filter.startswith('JPEG') else '.bmp' if selected_filter.startswith('BMP') else '.png'
            path += suffix
        if not self.image().save(path):
            QMessageBox.warning(self, 'Cannot save image', 'The image could not be saved.')
