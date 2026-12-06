from PySide6.QtCore import (
    Qt
)

from PySide6.QtWidgets import (
    QApplication,
    QStyleFactory,
    QMainWindow
)

import sys

from src.ui.ui_main_window import Ui_MainWindow

class MainWindow(QMainWindow):
    '''
        @brief  Инициализация приложения.
    '''

    def __init__(self, parent=None):
        super().__init__(parent)
        # Инициализация gui окна.
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        # Включение для отслеживания курсора мышки с последующим изменением размеров окна.
        self.setMouseTracking(True)


# [1.5]
'''
    @brief  Точка входа в приложение.
'''
if __name__ == "__main__":
    # и получение информации о текущей теме
    app = QApplication(sys.argv)
    # app.setStyle(QStyleFactory.create("Fusion"))
    # # Темы приложения светлые: принудительно используем светлую схему,
    # # иначе в тёмном режиме ОС (например, macOS) текст становится белым на белом фоне.
    # # setColorScheme доступен начиная с Qt 6.8.
    # if hasattr(app.styleHints(), "setColorScheme"):
    #     app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    mw = MainWindow()
    mw.show()
    sys.exit(app.exec())
