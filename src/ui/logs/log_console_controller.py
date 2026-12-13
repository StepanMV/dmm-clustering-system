"""Log console presentation and toolbar actions."""
import logging
import re
from pathlib import Path
from PySide6.QtCore import QObject, QSize, Slot
from PySide6.QtGui import QColor, QFontDatabase, QIcon, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QPlainTextEdit, QToolButton
from src.core.app_logging import log_buffer


class LogConsoleController(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.console = window.findChild(QPlainTextEdit, 'log_console')
        self.console.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        for name, icon, label, action in (
            ('clear_logs_button', 'delete.png', 'Clear logs', self.console.clear),
            ('save_logs_button', 'download.png', 'Save logs to file', self.save_logs),
            ('copy_logs_button', 'copy.png', 'Copy logs to clipboard', self.copy_logs),
        ):
            button = window.findChild(QToolButton, name)
            button.setIcon(QIcon(f':/icons/{icon}'))
            button.setIconSize(QSize(18, 18))
            button.setFixedSize(28, 28)
            # The supplied PNGs have black strokes; keep them legible in dark themes.
            button.setStyleSheet(
                'QToolButton { background: #e8edf2; border: 1px solid #99a3ad; border-radius: 4px; } '
                'QToolButton:hover { background: #dcecff; border-color: #5794d8; } '
                'QToolButton:pressed { background: #accff3; }')
            button.setAccessibleName(label)
            button.clicked.connect(action)
        for message in log_buffer.subscribe(self._append_log):
            self._append_log(message)

    @Slot(str)
    def _append_log(self, message):
        """Append literal log text, coloring only its fixed-width severity field."""
        console = self.console
        scrollbar = console.verticalScrollBar()
        follow = scrollbar.value() >= scrollbar.maximum()
        position = scrollbar.value()
        cursor = QTextCursor(console.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        normal = QTextCharFormat()
        normal.setForeground(console.palette().text())
        dark = console.palette().base().color().lightness() < 128
        colors = ({'INFO': '#70b7ff', 'WARNING': '#ffcd70', 'ERROR': '#ff9292', 'CRITICAL': '#ff9292'}
                  if dark else
                  {'INFO': '#175a9e', 'WARNING': '#8a5700', 'ERROR': '#b42318', 'CRITICAL': '#b42318'})
        match = re.match(r'^\d{2}:\d{2}:\d{2}  (?P<level>[A-Z]+)', message)
        cursor.beginEditBlock()
        if not console.document().isEmpty():
            cursor.insertBlock()
        if match and match['level'] in colors:
            cursor.insertText(message[:match.start('level')], normal)
            severity = QTextCharFormat(normal)
            severity.setForeground(QColor(colors[match['level']]))
            cursor.insertText(match['level'], severity)
            cursor.insertText(message[match.end('level'):], normal)
        else:
            cursor.insertText(message, normal)
        cursor.endEditBlock()
        scrollbar.setValue(scrollbar.maximum() if follow else position)

    def copy_logs(self):
        QApplication.clipboard().setText(self.console.toPlainText())

    def save_logs(self):
        filename, _ = QFileDialog.getSaveFileName(
            self.window, 'Save logs', 'clustering.log', 'Log files (*.log);;Text files (*.txt);;All files (*)')
        if not filename:
            return
        try:
            Path(filename).write_text(self.console.toPlainText(), encoding='utf-8')
        except OSError as error:
            logging.getLogger('clustsystem.logs').exception('Could not save logs')
            QMessageBox.warning(self.window, 'Save logs', f'Could not save logs: {error}')

