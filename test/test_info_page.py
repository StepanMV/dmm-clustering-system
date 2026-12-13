import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QFile, QUrl
from PySide6.QtWidgets import QApplication, QTabWidget
from src.ui.info.info_page import InfoPage
from src.ui.main_window.main_window import MainWindow
from src.core.config_manager import ConfigManager


class InfoPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.page = InfoPage()

    def tearDown(self):
        self.page.close()
        self.page.deleteLater()
        self.app.processEvents()

    def test_all_pages_are_embedded_and_render(self):
        for page_id, title, filename in InfoPage.PAGES:
            self.assertTrue(QFile.exists(f':/docs/{filename}'))
            self.page.open_page(page_id)
            text = self.page.browser.toPlainText()
            self.assertIn(title, text)
            self.assertNotIn('Ошибка загрузки', text)

    def test_navigation_history(self):
        self.page.open_page('datasets')
        self.page.open_page('results')
        self.page.back_button.click()
        self.assertIn('Генерация и загрузка', self.page.browser.toPlainText())
        self.page.forward_button.click()
        self.assertTrue(self.page.browser.toPlainText().startswith('Результаты'))

    def test_filter_and_link_routing(self):
        self.page.search.setText('ЖУРНАЛ')
        visible = [self.page.list.item(i).text() for i in range(self.page.list.count())
                   if not self.page.list.item(i).isHidden()]
        self.assertEqual(visible, ['Журнал'])
        destinations = []
        self.page.navigateRequested.connect(destinations.append)
        self.page.browser.anchorClicked.emit(QUrl('app://tab/results'))
        self.assertEqual(destinations, ['tab/results'])
        self.page.open_page('quickstart')
        self.assertEqual(self.page.search.text(), '')

    def test_document_links_have_known_destinations(self):
        import re
        page_ids = {page_id for page_id, _, _ in InfoPage.PAGES}
        for _, _, filename in InfoPage.PAGES:
            resource = QFile(f':/docs/{filename}')
            from PySide6.QtCore import QIODevice
            self.assertTrue(resource.open(QIODevice.OpenModeFlag.ReadOnly))
            text = bytes(resource.readAll()).decode('utf-8')
            resource.close()
            for kind, destination in re.findall(r'app://(page|tab)/([a-z]+)', text):
                with self.subTest(filename=filename, destination=destination):
                    self.assertIn(destination, page_ids if kind == 'page' else
                                  {'datasets', 'algorithms', 'results', 'logs'})

    def test_main_window_links(self):
        with TemporaryDirectory() as folder:
            window = MainWindow(ConfigManager(), Path(folder) / 'config.json')
            try:
                window.info_page.browser.anchorClicked.emit(QUrl('app://tab/results'))
                tabs = window.findChild(QTabWidget, 'tab_widget')
                self.assertEqual(tabs.currentWidget().objectName(), 'results_tab')
                window.info_page.browser.anchorClicked.emit(QUrl('app://page/logs'))
                self.assertTrue(window.info_page.browser.toPlainText().startswith('Журнал'))
            finally:
                window.close()
                window.deleteLater()


if __name__ == '__main__':
    unittest.main()
