"""Regression coverage for dataset transforms and embedded images."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QMessageBox
import src.generation
from src.core.config_manager import ConfigManager
from src.core.generation_strategy_manager import GenerationStrategiesManager as Manager
from src.ui.main_window.main_window import MainWindow
from src.core.image_dataset import decode_image
from src.ui.generator_selection.generator_selection import GeneratorSelection


class GeneratorExtensions(unittest.TestCase):
    def test_transforms_and_reproducibility(self):
        for name in Manager.available():
            with self.subTest(name=name):
                config = Manager.create_config(name).parameters
                generator = Manager.create(name)
                before = generator.generate(config)
                config.update(scale_x=2.0, offset_x=3.0)
                after = generator.generate(config)
                np.testing.assert_allclose(after.points[:, 0], before.points[:, 0] * 2 + 3)
                for original, transformed in zip(before.guides, after.guides):
                    np.testing.assert_allclose(transformed[:, 0], original[:, 0] * 2 + 3)
                np.testing.assert_array_equal(after.points, generator.generate(config).points)

    def test_high_dimensions_ignore_transforms(self):
        for name in ('make_blobs', 'normal', 'exponential', 'binomial'):
            config = Manager.create_config(name).parameters
            config['n_features'] = 4
            initial = Manager.create(name).generate(config).points
            config.update(offset_x=10, scale_x=5)
            np.testing.assert_array_equal(Manager.create(name).generate(config).points, initial)

    def test_distribution_ranges(self):
        for name in ('exponential', 'binomial'):
            config = Manager.create_config(name).parameters
            result = Manager.create(name).generate(config)
            self.assertGreaterEqual(result.points.min(), 0)
            if name == 'binomial':
                self.assertLessEqual(result.points.max(), config['n'])

    def test_visibility_tracks_dimensions(self):
        app = QApplication.instance() or QApplication([])
        dialog = GeneratorSelection()
        dialog.show()
        app.processEvents()
        editors = dialog.parameter_editor.parameter_widgets
        self.assertFalse(editors['scale_x'].isHidden())
        self.assertTrue(editors['scale_z'].isHidden())
        editors['n_features'].setValue(4)
        self.assertTrue(editors['scale_x'].isHidden())
        editors['n_features'].setValue(3)
        self.assertFalse(editors['scale_z'].isHidden())
        dialog.close()


class ImageDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_import_reload_and_edit(self):
        with TemporaryDirectory() as directory:
            image_path = Path(directory) / 'input.png'
            image = QImage(12, 8, QImage.Format.Format_RGB32)
            image.fill(0xffee0000)
            self.assertTrue(image.save(str(image_path)))
            path = Path(directory) / 'configs.json'
            manager = ConfigManager()
            window = MainWindow(manager, path)
            with patch('src.ui.datasets.dataset_controller.QFileDialog.getOpenFileName', return_value=(str(image_path), '')):
                window.dataset_cards.image_button.click()
            record = manager.list('dataset')[0]
            self.assertEqual(record.definition_id, 'image')
            image_path.unlink()
            restored = ConfigManager.load(path)
            self.assertEqual(decode_image(restored.get(record.id).parameters['data']).width(), 12)
            window.dataset_controller.refresh_datasets()
            card = window.dataset_cards.cards[0]
            self.assertFalse(card.picture.isHidden())
            with patch('src.ui.datasets.dataset_controller.QInputDialog.getText', return_value=('Renamed', True)), patch('src.ui.datasets.dataset_controller.QMessageBox.question', return_value=QMessageBox.StandardButton.No):
                card.edit_button.click()
            self.assertEqual(ConfigManager.load(path).get(record.id).name, 'Renamed')
            window.dataset_cards.cards[0].disable_button.click()
            self.assertFalse(ConfigManager.load(path).get(record.id).enabled)
            self.assertTrue(window.dataset_cards.cards[0].edit_button.isEnabled())
            window.dataset_cards.cards[0].delete_button.click()
            self.assertEqual(ConfigManager.load(path).list('dataset'), [])
            window.close()

    def test_invalid_image_rejected(self):
        with self.assertRaises(ValueError):
            decode_image('not base64!')

    def test_oversized_and_failed_save_leave_no_record(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'large.png'
            image = QImage(2049, 2, QImage.Format.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(str(path)))
            manager = ConfigManager()
            window = MainWindow(manager, Path(directory) / 'configs.json')
            with patch('src.ui.datasets.dataset_controller.QFileDialog.getOpenFileName', return_value=(str(path), '')), patch('src.ui.datasets.dataset_controller.QMessageBox.critical') as error:
                window.dataset_controller.add_image()
            self.assertEqual(manager.list('dataset'), [])
            error.assert_called_once()
            image = QImage(4, 4, QImage.Format.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(str(path)))
            with patch('src.ui.datasets.dataset_controller.QFileDialog.getOpenFileName', return_value=(str(path), '')), patch('src.ui.datasets.dataset_controller.QMessageBox.critical') as error, patch.object(manager, 'save', side_effect=OSError('failure')):
                window.dataset_controller.add_image()
            self.assertEqual(manager.list('dataset'), [])
            error.assert_called_once()
            window.close()
