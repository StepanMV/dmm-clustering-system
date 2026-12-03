from PySide6.QtCore import (
    Qt
)

from PySide6.QtWidgets import (
    QApplication,
    QStyleFactory
)

from src.ui.main_window import (
    init_config_app,
    MainWindow
)

import sys

# [1.5]
'''
    @brief  Точка входа в приложение.
'''
if __name__ == "__main__":
    init_config_app()  # Инициализация метаданных приложения для возможности обращения по ним к реестру ОС
    # и получение информации о текущей теме
    app = QApplication(sys.argv)
    app.setStyle(QStyleFactory.create("Fusion"))
    # Темы приложения светлые: принудительно используем светлую схему,
    # иначе в тёмном режиме ОС (например, macOS) текст становится белым на белом фоне.
    # setColorScheme доступен начиная с Qt 6.8.
    if hasattr(app.styleHints(), "setColorScheme"):
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    mw = MainWindow()
    mw.show()
    sys.exit(app.exec())
