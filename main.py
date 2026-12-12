"""Launch the main window with saved configurations."""
import sys
from pathlib import Path

from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QApplication, QMessageBox

from src.ui.main_window.main_window import MainWindow
from src.util.config_manager import ConfigManager


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName('ClustSystem')
    data_dir = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation))
    path = data_dir / 'configs.json'
    try:
        manager = ConfigManager.load(path) if path.exists() else ConfigManager()
    except (OSError, ValueError) as error:
        QMessageBox.critical(None, 'Cannot load configurations', str(error))
        return 1
    window = MainWindow(manager, path)
    window.show()
    return app.exec()


if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    sys.exit(main())
