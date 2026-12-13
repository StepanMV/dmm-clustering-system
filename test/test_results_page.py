import unittest

import numpy as np
from PySide6.QtWidgets import QApplication

from src.ui.generator_selection.preview import OTHER_COLOR, PALETTE
from src.ui.results.results_page import ResultRecord, ResultsPage


def make_record(dataset_id='dataset-1', algorithm_id='algorithm-1', **kwargs):
    return ResultRecord(dataset_id, 'Набор данных', algorithm_id, 'Алгоритм',
                        np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([0, 1]), **kwargs)


class ResultsPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def test_pending_preview_callback_is_disconnected_when_page_is_deleted(self):
        from PySide6.QtCore import QCoreApplication, QEvent
        from unittest.mock import patch
        page = ResultsPage()
        with patch.object(page, '_load_visible_previews') as load:
            page._schedule_previews()
            page.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            self.application.processEvents()
            load.assert_not_called()

    def test_groups_use_ids_and_cards_survive_reflow(self):
        page = ResultsPage()
        first = make_record(accuracy=None)
        page.add_result(first)
        card = page._cards_by_record[id(first)]
        page.add_result(make_record(dataset_id='dataset-1', algorithm_id='algorithm-2'))
        self.assertEqual(len(page._groups), 1)
        self.assertEqual(card.title_label.text(), 'Алгоритм')
        self.assertIn('Точность: N/A', card.details_label.text())
        self.assertIn('совпадающих с эталонными', card.details_label.toolTip())
        page.resize(1000, 700)
        page._reflow_groups()
        self.assertIs(page._cards_by_record[id(first)], card)
        page.group_by_algorithm.setChecked(True)
        self.application.processEvents()
        self.assertEqual(card.title_label.text(), 'Набор данных')
        self.assertTrue(all(box.parent() is page.contents for box, _, _ in page._groups.values()))

    def test_regrouping_hides_retired_groups_immediately(self):
        page = ResultsPage()
        page.show()
        page.add_result(make_record())
        self.application.processEvents()
        old_group = next(iter(page._groups.values()))[0]
        self.assertTrue(old_group.isVisible())
        page.group_by_algorithm.setChecked(True)
        # Before deferred deletion is delivered, old titles must not paint over new groups.
        self.assertTrue(old_group.isHidden())
        page.close()
        page.deleteLater()

    def test_clearing_deletes_cards_instead_of_orphaning_them(self):
        from PySide6.QtCore import QCoreApplication, QEvent
        from shiboken6 import isValid
        page = ResultsPage()
        record = make_record()
        page.add_result(record)
        card = page._cards_by_record[id(record)]
        page.clear_results()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertFalse(isValid(card))
        page.deleteLater()

    def test_completion_order_does_not_affect_group_or_card_order(self):
        from types import SimpleNamespace
        page = ResultsPage()
        page.set_run_order([SimpleNamespace(id='d2'), SimpleNamespace(id='d1')],
                           [SimpleNamespace(id='a2'), SimpleNamespace(id='a1')])
        for dataset, algorithm in [('d1', 'a1'), ('d2', 'a1'), ('d1', 'a2'), ('d2', 'a2')]:
            page.add_result(make_record(dataset_id=dataset, algorithm_id=algorithm))
        boxes = [page.contents_layout.itemAt(i).widget() for i in range(2)]
        self.assertEqual(boxes, [page._groups['d2'][0], page._groups['d1'][0]])
        for _, grid, _ in page._groups.values():
            self.assertEqual([grid.itemAt(i).widget().record.algorithm_id for i in range(2)], ['a2', 'a1'])
        page.group_by_algorithm.setChecked(True)
        self.assertIs(page.contents_layout.itemAt(0).widget(), page._groups['a2'][0])
        for _, grid, _ in page._groups.values():
            self.assertEqual([grid.itemAt(i).widget().record.dataset_id for i in range(2)], ['d2', 'd1'])
        page.deleteLater()

    def test_running_disables_clear_and_image_uses_labels(self):
        page = ResultsPage()
        record = ResultRecord('image', 'Изображение', 'algorithm', 'Алгоритм', np.zeros(4),
                              np.array([0, 1, 1, 0]), image_shape=(2, 2))
        page.add_result(record)
        card = page._cards_by_record[id(record)]
        page.set_running(True)
        self.assertFalse(page.clear_button.isEnabled())
        page.clear_results()
        self.assertEqual(len(page._cards_by_record), 1)
        page.set_running(False)
        card.activate_preview()
        image = card.preview.axes.images[0]
        self.assertTrue(np.array_equal(np.asarray(image.get_array()), np.array([[0, 1], [1, 0]])))
        self.assertEqual(list(image.cmap.colors), [*PALETTE, OTHER_COLOR])

    def test_preview_loaded_after_card_layout_fills_its_reserved_host(self):
        page = ResultsPage()
        page.resize(700, 600)
        page.show()
        record = make_record()
        page.add_result(record)
        self.application.processEvents()
        card = page._cards_by_record[id(record)]
        card.activate_preview()
        self.application.processEvents()
        self.assertGreaterEqual(card.preview_host.minimumHeight(), 190)
        self.assertEqual(card.preview.size(), card.preview_host.contentsRect().size())
        card.preview.fullscreen_button.click()
        self.application.processEvents()
        self.assertIs(card.preview.parentWidget(), card.preview._fullscreen_dialog)
        card.preview.fullscreen_button.click()
        self.application.processEvents()
        self.assertIs(card.preview.parentWidget(), card.preview_host)
        self.assertEqual(card.preview.size(), card.preview_host.contentsRect().size())
        card.preview.fullscreen_button.click()
        self.application.processEvents()
        self.assertIsNotNone(card.preview._fullscreen_dialog)
        page.clear_results()
        self.application.processEvents()
        self.assertIsNone(card.preview._fullscreen_dialog)
        page.close()

    def test_run_button_becomes_stop_and_emits_stop_request(self):
        page = ResultsPage()
        stopped = []
        page.stopRequested.connect(lambda: stopped.append(True))
        page.set_running(True)
        self.assertTrue(page.run_button.isEnabled())
        self.assertEqual(page.run_button.text(), 'Остановить')
        page.run_button.click()
        self.assertEqual(stopped, [True])
        page.set_running(True, cancelling=True)
        self.assertEqual(page.run_button.text(), 'Отмена...')

    def test_image_palette_overflow_and_feature_caveat(self):
        page = ResultsPage()
        record = ResultRecord('image', 'Изображение', 'algorithm', 'Алгоритм',
                              np.zeros((2, 4)), np.array([0, 99]), image_shape=(1, 2))
        page.add_result(record)
        card = page._cards_by_record[id(record)]
        self.assertIn('первые 3 признака', card.details_label.text())
        card.activate_preview()
        self.assertTrue(np.array_equal(np.asarray(card.preview.axes.images[0].get_array()),
                                       np.array([[0, len(PALETTE)]])))


if __name__ == '__main__':
    unittest.main()
