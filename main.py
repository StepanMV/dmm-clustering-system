import sys
from pathlib import Path

from PySide6.QtCore import QLibraryInfo, QLocale, QStandardPaths, QTranslator
from PySide6.QtWidgets import QApplication, QMessageBox

from src.ui.main_window.main_window import MainWindow
from src.core.default_config import load_startup_config


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName('ClustSystem')
    qt_translator = QTranslator(app)
    if qt_translator.load(QLocale('ru_RU'), 'qtbase', '_',
                          QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
        app.installTranslator(qt_translator)
    data_dir = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation))
    path = data_dir / 'configs.json'
    try:
        manager = load_startup_config(path)
    except (OSError, ValueError) as error:
        QMessageBox.critical(None, 'Не удалось загрузить конфигурации', str(error))
        return 1
    window = MainWindow(manager, path)
    window.show()
    return app.exec()


if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    sys.exit(main())
