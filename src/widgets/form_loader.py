"""Load a Designer form inside a reusable widget without generated Python files."""
from pathlib import Path

from PySide6.QtCore import QFile, QIODevice
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QVBoxLayout


def load_widget_form(source_file, parent, *, custom_widgets=()):
    """Load the sibling .ui form and give it a margin-free wrapper layout."""
    path = Path(source_file).with_suffix('.ui')
    file = QFile(str(path))
    if not file.open(QIODevice.OpenModeFlag.ReadOnly):
        raise RuntimeError(f'Cannot open {path}: {file.errorString()}')
    loader = QUiLoader()
    for widget in custom_widgets:
        loader.registerCustomWidget(widget)
    try:
        form = loader.load(file, parent)
    finally:
        file.close()
    if form is None:
        raise RuntimeError(f'Cannot load {path}: {loader.errorString()}')
    layout = QVBoxLayout(parent)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(form)
    return form
