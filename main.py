"""Launch the algorithm-selection dialog as a standalone test."""

import sys
from pprint import pprint

from PySide6.QtWidgets import QApplication, QDialog

from src.ui.algorithm_selection.algorithm_selection import AlgorithmSelection


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    dialog = AlgorithmSelection()
    if dialog.exec() == QDialog.DialogCode.Accepted:
        config = dialog.selected_config()
        print(f"Selected strategy: {config.strategy_id}")
        print("Parameters:")
        pprint(config.parameters, sort_dicts=False)
    else:
        print("Selection cancelled.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
