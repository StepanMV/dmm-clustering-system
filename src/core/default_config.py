from __future__ import annotations

from pathlib import Path
import tempfile

from PySide6.QtCore import QFile, QIODevice

from src.core.config_manager import ConfigManager


DEFAULT_CONFIG_RESOURCE = ':/default_config.json'


def _read_bundled_default() -> bytes:
    # Importing the generated module registers resource.qrc with Qt before QFile
    # attempts to resolve its resource path.
    import resources.icons_resource  # noqa: F401

    resource = QFile(DEFAULT_CONFIG_RESOURCE)
    if not resource.open(QIODevice.OpenModeFlag.ReadOnly):
        raise OSError(f'Не удалось прочитать встроенные конфигурации по умолчанию: {resource.errorString()}')
    try:
        return bytes(resource.readAll())
    finally:
        resource.close()


def _validate_default(contents: bytes, directory: Path) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile('wb', dir=directory, prefix='.default-config-', suffix='.json',
                                         delete=False) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(contents)
        ConfigManager.load(temporary_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def load_startup_config(path: str | Path) -> ConfigManager:
    path = Path(path)
    if path.exists():
        return ConfigManager.load(path)

    path.parent.mkdir(parents=True, exist_ok=True)
    contents = _read_bundled_default()
    _validate_default(contents, path.parent)
    try:
        with path.open('xb') as destination:
            destination.write(contents)
    except FileExistsError:
        # Another application instance initialized the file after the existence
        # check. Its content, rather than a second seed, is authoritative.
        pass
    return ConfigManager.load(path)
