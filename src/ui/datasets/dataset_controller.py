from copy import deepcopy
from dataclasses import asdict
import logging
from pathlib import Path

from PySide6.QtCore import QObject
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QDialog, QFileDialog, QInputDialog, QMessageBox

from src.core.config_manager import SavedConfig
from src.widgets.configuration_cards.configuration_cards import ConfigurationCards
from src.core.image_dataset import IMAGE_ID, decode_image, load_image
from src.core.generation_strategy_manager import (
    GenerationStrategiesManager, MERGED_DATASET_ID, generate_merged_dataset,
)
from src.ui.generator_selection.generator_selection import GeneratorSelection
from src.ui.generator_selection.preview import PREVIEW_SAMPLE_LIMIT


class DatasetController(QObject):
    def __init__(self, window, parent):
        super().__init__(window)
        self.window = window
        self.manager = window.manager
        self.config_path = window.config_path
        self._dataset_previews = {}
        self.cards = cards = ConfigurationCards(
            parent, registry=GenerationStrategiesManager, kind='dataset',
            picture_factory=self._dataset_picture, preview_factory=self._dataset_result)
        cards.addRequested.connect(self.add_dataset)
        cards.addImageRequested.connect(self.add_image)
        cards.mergeRequested.connect(self.merge_datasets)
        cards.splitRequested.connect(self.split_dataset)
        cards.editRequested.connect(self.edit_dataset)
        cards.deleteRequested.connect(self.delete_dataset)
        cards.enabledChangeRequested.connect(self.set_dataset_enabled)
        self.refresh_datasets()

    def _dataset_picture(self, config):
        if config.definition_id != IMAGE_ID:
            return None
        key = (config.definition_id, repr(config.parameters))
        cached = self._dataset_previews.get(config.id)
        if cached is not None and cached[0] == key:
            return cached[1]
        try:
            pixmap = QPixmap.fromImage(decode_image(config.parameters.get('data')))
        except (KeyError, ValueError, TypeError, OverflowError, MemoryError):
            pixmap = None
        self._dataset_previews[config.id] = (key, pixmap)
        return pixmap

    def _dataset_result(self, config):
        parameters = deepcopy(config.parameters)
        if config.definition_id == MERGED_DATASET_ID:
            return generate_merged_dataset(parameters, sample_limit=PREVIEW_SAMPLE_LIMIT)
        if parameters.get('n_samples', 0) > PREVIEW_SAMPLE_LIMIT:
            parameters['n_samples'] = PREVIEW_SAMPLE_LIMIT
        return GenerationStrategiesManager.create(config.definition_id).generate(parameters)

    def refresh_datasets(self):
        configs = self.manager.list('dataset')
        ids = {config.id for config in configs}
        self._dataset_previews = {key: value for key, value in self._dataset_previews.items() if key in ids}
        self.cards.set_configs(configs)

    def add_dataset(self):
        if self.window._results_worker is not None:
            return
        dialog = GeneratorSelection(self.window, existing_names=self.manager.names('dataset'))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        saved = None
        try:
            saved = self.manager.add_generation(dialog.selected_config())
            self.manager.save(self.config_path)
        except (OSError, ValueError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            if saved is not None:
                self.manager.remove(saved.id)
            QMessageBox.critical(self.window, 'Не удалось сохранить конфигурацию', str(error))
            return
        self.refresh_datasets()

    def add_image(self):
        if self.window._results_worker is not None:
            return
        path, _ = QFileDialog.getOpenFileName(self.window, 'Добавить набор данных из изображения', '', 'Изображения (*.png *.jpg *.jpeg *.bmp *.webp)')
        if not path:
            return
        try:
            parameters = load_image(path)
            base = Path(path).stem or 'Изображение'
            name = base
            suffix = 1
            names = self.manager.names('dataset')
            while name in names:
                name = f'{base}-{suffix}'
                suffix += 1
            saved = self.manager.add(SavedConfig('dataset', IMAGE_ID, name, parameters))
            try:
                self.manager.save(self.config_path)
            except (OSError, ValueError):
                self.manager.remove(saved.id)
                raise
        except (OSError, ValueError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            QMessageBox.critical(self.window, 'Не удалось добавить изображение', str(error))
            return
        self.refresh_datasets()

    def edit_image(self, original):
        if self.window._results_worker is not None:
            return
        name, accepted = QInputDialog.getText(self.window, 'Редактировать набор данных из изображения', 'Название:', text=original.name)
        if not accepted:
            return
        if not name.strip():
            QMessageBox.warning(self.window, 'Недопустимое название', 'Название не может быть пустым.')
            return
        updated = deepcopy(original)
        updated.name = name.strip()
        replace = QMessageBox.question(self.window, 'Заменить изображение', 'Выбрать другое изображение?')
        if replace == QMessageBox.StandardButton.Yes:
            path, _ = QFileDialog.getOpenFileName(self.window, 'Заменить изображение', '', 'Изображения (*.png *.jpg *.jpeg *.bmp *.webp)')
            if not path:
                return
            try:
                updated.parameters = load_image(path)
            except (OSError, ValueError) as error:
                logging.getLogger('clustsystem.ui').warning('%s', error)
                QMessageBox.critical(self.window, 'Не удалось загрузить изображение', str(error))
                return
        self._update_dataset(original, updated)

    def edit_dataset(self, config_id):
        if self.window._results_worker is not None:
            return
        original = self.manager.get(config_id)
        if original.definition_id == MERGED_DATASET_ID:
            name, accepted = QInputDialog.getText(self.window, 'Переименовать объединённый набор данных', 'Название:', text=original.name)
            if accepted and name.strip():
                updated = deepcopy(original)
                updated.name = name.strip()
                self._update_dataset(original, updated)
            elif accepted:
                QMessageBox.warning(self.window, 'Недопустимое название', 'Название не может быть пустым.')
            return
        if original.definition_id == IMAGE_ID:
            self.edit_image(original)
            return
        if original.definition_id not in GenerationStrategiesManager.available():
            QMessageBox.warning(self.window, 'Генератор недоступен',
                                'Эту конфигурацию нельзя редактировать, пока её генератор недоступен.')
            return
        dialog = GeneratorSelection(self.window, existing_names=self.manager.names('dataset'),
                                    initial_config=original.to_generation())
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        edited = dialog.selected_config()
        updated = deepcopy(original)
        updated.name = edited.name
        updated.parameters = deepcopy(edited.parameters)
        self._update_dataset(original, updated)

    def _replace_datasets(self, removed, added):
        if self.window._results_worker is not None:
            return
        # Restore the entire collection and ordering if validation or persistence fails.
        before = deepcopy(self.manager._configs)
        try:
            for config in removed:
                self.manager.remove(config.id)
            for config in added:
                self.manager.add(config)
            self.manager.save(self.config_path)
        except (OSError, ValueError, KeyError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            self.manager._configs = before
            QMessageBox.critical(self.window, 'Не удалось сохранить конфигурацию', str(error))
            return False
        self.refresh_datasets()
        return True

    def merge_datasets(self, source_id, target_id):
        if self.window._results_worker is not None:
            return
        try:
            source, target = self.manager.get(source_id), self.manager.get(target_id)
            def members(config):
                if config.definition_id == MERGED_DATASET_ID:
                    return deepcopy(config.parameters['members'])
                if config.definition_id not in GenerationStrategiesManager.available():
                    raise ValueError('Объединять можно только доступные сгенерированные наборы данных.')
                return [asdict(config)]
            combined = members(source) + members(target)
            generate_merged_dataset({'members': combined}, sample_limit=PREVIEW_SAMPLE_LIMIT)
            merged = SavedConfig('dataset', MERGED_DATASET_ID, f'{source.name} + {target.name}',
                                 {'members': combined}, enabled=source.enabled or target.enabled)
        except (KeyError, ValueError, TypeError, OverflowError, MemoryError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            QMessageBox.warning(self.window, 'Не удалось объединить наборы данных', str(error))
            return
        self._replace_datasets([source, target], [merged])

    def split_dataset(self, config_id):
        if self.window._results_worker is not None:
            return
        original = self.manager.get(config_id)
        if original.definition_id != MERGED_DATASET_ID:
            return
        try:
            members = [SavedConfig(**member) for member in original.parameters['members']]
        except (KeyError, TypeError, ValueError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            QMessageBox.warning(self.window, 'Не удалось разделить набор данных', str(error))
            return
        self._replace_datasets([original], members)

    def set_dataset_enabled(self, config_id, enabled):
        if self.window._results_worker is not None:
            return
        original = self.manager.get(config_id)
        updated = deepcopy(original)
        updated.enabled = enabled
        self._update_dataset(original, updated)

    def _update_dataset(self, original, updated):
        if self.window._results_worker is not None:
            return
        try:
            self.manager.update(updated)
            self.manager.save(self.config_path)
        except (OSError, ValueError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            self.manager.update(original)
            QMessageBox.critical(self.window, 'Не удалось сохранить конфигурацию', str(error))
            return
        self.refresh_datasets()

    def delete_dataset(self, config_id):
        if self.window._results_worker is not None:
            return
        original = self.manager.get(config_id)
        self.manager.remove(config_id)
        try:
            self.manager.save(self.config_path)
        except (OSError, ValueError) as error:
            logging.getLogger('clustsystem.ui').warning('%s', error)
            self.manager.add(original)
            QMessageBox.critical(self.window, 'Не удалось удалить конфигурацию', str(error))
            return
        self.refresh_datasets()

