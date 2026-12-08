"""Offscreen checks for square graphics view and image export."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QGraphicsScene
from src.widgets.square_graphics_view.square_graphics_view import SquareGraphicsView


class SquareGraphicsViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.widget = SquareGraphicsView()
        self.scene = QGraphicsScene(self.widget)
        self.scene.setSceneRect(0, 0, 100, 100)
        self.scene.setBackgroundBrush(QColor('red'))
        self.widget.view.setScene(self.scene)
        self.widget.resize(360, 220)
        self.widget.show()
        self.app.processEvents()

    def tearDown(self):
        self.widget.close()
        self.app.processEvents()

    def test_square_at_different_aspect_ratios(self):
        for width, height in ((360, 220), (180, 350), (250, 250)):
            self.widget.resize(width, height)
            self.app.processEvents()
            view = self.widget.view.geometry()
            self.assertEqual(view.width(), view.height())
            self.assertEqual(view.width(), min(width, height))
            for button in (self.widget.save_button, self.widget.copy_button):
                self.assertTrue(view.contains(button.geometry()))
                self.assertEqual(button.width(), button.height())

    def test_clipboard_and_save_contain_view_not_buttons(self):
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / 'image')
            with patch('src.widgets.square_graphics_view.square_graphics_view.QFileDialog.getSaveFileName',
                       return_value=(path, 'PNG image (*.png)')):
                self.widget.save_button.click()
            image = QImage(path + '.png')
            self.assertFalse(image.isNull())
            self.assertEqual(image.pixelColor(image.width() // 2, image.height() // 2), QColor('red'))
            self.widget.copy_button.click()
            copied = self.app.clipboard().image()
            self.assertEqual(copied.size(), image.size())
            self.assertEqual(copied.pixelColor(copied.width() // 2, copied.height() // 2), QColor('red'))

    def test_cancel_and_save_failure(self):
        with patch('src.widgets.square_graphics_view.square_graphics_view.QFileDialog.getSaveFileName',
                   return_value=('', '')):
            with patch.object(self.widget, 'image') as capture:
                self.widget.save_button.click()
                capture.assert_not_called()
        with patch('src.widgets.square_graphics_view.square_graphics_view.QFileDialog.getSaveFileName',
                   return_value=('missing-dir/image.png', 'PNG image (*.png)')):
            with patch('src.widgets.square_graphics_view.square_graphics_view.QMessageBox.warning') as warning:
                self.widget.save_button.click()
                warning.assert_called_once()


if __name__ == '__main__':
    unittest.main()
