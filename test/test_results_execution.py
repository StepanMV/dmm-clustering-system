"""Execution, scoring, and spawned-process regression tests."""
import base64
import os
import multiprocessing as mp
import time
import unittest
from unittest.mock import Mock, patch
import numpy as np
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QBuffer, QByteArray, QIODevice
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
import src.generation
import src.algorithms
from src.core.config_manager import SavedConfig
from src.core.generation_strategy_manager import GenerationStrategiesManager
from src.core.algorithm_strategy_manager import AlgorithmStrategiesManager
from src.ui.results.results_worker import ResultsWorker
from src.core.results_execution import (AlgorithmRecord, DatasetRecord,
                                        algorithm_records, execute_results, hungarian_accuracy,
                                        materialize_dataset_cancellable, materialize_datasets)



def _stalled_process():
    time.sleep(30)

class ExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def configs(self):
        generator = GenerationStrategiesManager.create_config('make_blobs')
        generator.parameters['n_samples'] = 30
        dataset = SavedConfig('dataset', generator.strategy_id, 'Blobs', generator.parameters)
        algorithm = AlgorithmStrategiesManager.create_config('kmeans_sk')
        return dataset, SavedConfig('algorithm', algorithm.strategy_id, 'KMeans', algorithm.parameters)

    def test_accuracy_matching_noise_and_unlabelled(self):
        self.assertEqual(hungarian_accuracy([0, 0, 1, 1], [8, 8, -1, -1]), 1.0)
        self.assertEqual(hungarian_accuracy([0, 0, 1, 1], [0, 0, 0, 0]), .5)
        self.assertIsNone(hungarian_accuracy(None, [0]))

    def test_metrics_reuse_existing_analysis_functions(self):
        from src.core.clustering_metrics import compute_clustering_metrics
        from src.core import clustering_metrics_algorithms as analysis
        points = np.array([[0., 0.], [0., 2.], [10., 0.], [10., 2.], [100., 100.]])
        labels = np.array([3, 3, 8, 8, -1])
        with patch.object(analysis, 'dunn_index', wraps=analysis.dunn_index) as dunn, \
             patch.object(analysis, 'dunn_index_mean', wraps=analysis.dunn_index_mean) as mean, \
             patch.object(analysis, 'compute_pairwise_davies_bouldin',
                          wraps=analysis.compute_pairwise_davies_bouldin) as db:
            metrics = compute_clustering_metrics(points, labels)
        self.assertAlmostEqual(metrics['dunn_index'], 5.)
        self.assertAlmostEqual(metrics['dunn_index_mean'], (10 + np.sqrt(104)) / 4)
        self.assertAlmostEqual(metrics['davies_bouldin_index'], .2)
        self.assertEqual(dunn.call_count, 1)
        self.assertEqual(mean.call_count, 1)
        self.assertEqual(db.call_count, 2)
        self.assertEqual(sum(map(len, dunn.call_args.args[0])), 4)

    def test_undefined_metrics_and_degenerate_clusters(self):
        from src.core.clustering_metrics import compute_clustering_metrics
        points = np.array([[0., 0.], [1., 0.]])
        for labels in ([0, 0], [-1, -1], [0, -1]):
            self.assertTrue(all(value is None for value in
                                compute_clustering_metrics(points, labels).values()))
        singleton_metrics = compute_clustering_metrics(points, [0, 1])
        self.assertIsNone(singleton_metrics['dunn_index'])
        self.assertIsNone(singleton_metrics['dunn_index_mean'])
        self.assertEqual(singleton_metrics['davies_bouldin_index'], 0.)
        coincident = compute_clustering_metrics(np.zeros((4, 2)), [0, 0, 1, 1])
        self.assertTrue(all(value is None for value in coincident.values()))

    def test_spawn_process_and_failure(self):
        dataset, algorithm = self.configs()
        data = materialize_datasets([dataset])
        outcomes = list(execute_results(data, algorithm_records([algorithm]), max_workers=1))
        self.assertEqual(len(outcomes), 1)
        self.assertIsNone(outcomes[0].error)
        self.assertEqual(len(outcomes[0].labels), 30)
        for name in ('dunn_index', 'dunn_index_mean', 'davies_bouldin_index'):
            self.assertIsNotNone(getattr(outcomes[0], name), name)
            self.assertTrue(np.isfinite(getattr(outcomes[0], name)), name)
        missing = SavedConfig('algorithm', 'missing', 'Missing', {})
        outcome = list(execute_results(data, algorithm_records([missing]), max_workers=1))[0]
        self.assertIn('KeyError', outcome.error)

    def test_metric_failure_is_logged_without_discarding_clustering(self):
        from src.core.results_execution import _run_one
        dataset = DatasetRecord('dataset', 'Test dataset',
                                np.array([[0., 0.], [0., 1.], [10., 0.], [10., 1.]]))
        algorithm = AlgorithmRecord('algorithm', 'Test algorithm', 'kmeans_sk', {})
        strategy = Mock()
        strategy.cluster_points.return_value = np.array([0, 0, 1, 1])
        with patch.object(AlgorithmStrategiesManager, 'create', return_value=strategy), \
             patch('src.core.clustering_metrics.compute_clustering_metrics',
                   side_effect=RuntimeError('metric regression')), \
             self.assertLogs('clustsystem.run', level='ERROR') as captured:
            result = _run_one(dataset, algorithm)
        self.assertIsNone(result.error)
        np.testing.assert_array_equal(result.labels, [0, 0, 1, 1])
        self.assertIsNotNone(result.run_time)
        self.assertIsNone(result.dunn_index)
        self.assertIn('Не удалось вычислить метрики для Test dataset / Test algorithm',
                      captured.output[0])
        self.assertIn('RuntimeError: metric regression', captured.output[0])

    def test_worker_reports_preparation_before_pair_progress(self):
        dataset, algorithm = self.configs()
        worker = ResultsWorker([dataset], [algorithm])
        events = []
        worker.preparationProgress.connect(lambda done, total, name: events.append(('prepare', done, total, name)))
        worker.progressChanged.connect(lambda done, total: events.append(('cluster', done, total)))
        materialized = DatasetRecord(dataset.id, dataset.name, np.array([[0., 0.], [1., 1.]]))
        with patch('src.ui.results.results_worker.materialize_dataset_cancellable',
                   return_value=([materialized], None, False)), \
             patch('src.ui.results.results_worker.execute_results', return_value=iter(())):
            worker.run()
        preparations = [event for event in events if event[0] == 'prepare']
        self.assertEqual(preparations, [('prepare', 0, 1, dataset.name), ('prepare', 1, 1, dataset.name)])
        self.assertEqual(events[-1], ('cluster', 0, 1))

    def test_image_rgb_and_input_unchanged(self):
        image = QImage(3, 2, QImage.Format.Format_RGB888)
        image.fill(0xff224466)
        data = QByteArray()
        buffer = QBuffer(data)
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        image.save(buffer, 'PNG')
        config = SavedConfig('dataset', 'image', 'Изображение', {'data': base64.b64encode(bytes(data)).decode('ascii')})
        result = materialize_datasets([config])[0]
        self.assertEqual(result.points.shape, (6, 3))
        self.assertEqual(result.image_shape, (2, 3))
        self.assertEqual(result.points[0].tolist(), [34, 68, 102])

    def test_cancelled_materialization_terminates_its_child(self):
        process = Mock()
        process.is_alive.return_value = True
        queue = Mock()
        queue.get.side_effect = [__import__('queue').Empty]
        context = Mock()
        context.Queue.return_value = queue
        context.Process.return_value = process
        with patch('src.core.results_execution.mp.get_context', return_value=context):
            datasets, error, cancelled = materialize_dataset_cancellable(
                {'id': 'dataset', 'definition_id': 'any', 'name': 'Набор данных', 'parameters': {}},
                Mock(side_effect=(False, True)), poll_interval=0)
        self.assertEqual(datasets, [])
        self.assertIsNone(error)
        self.assertTrue(cancelled)
        process.start.assert_called_once()
        process.terminate.assert_called_once()
        process.kill.assert_called_once()
        self.assertEqual(process.join.call_count, 2)
        process.join.assert_called_with(timeout=.5)
        queue.close.assert_called_once()

    def test_cancelled_pool_reaps_an_actual_stalled_child(self):
        # This models an algorithm process stuck in third-party/native work.
        from src.core.results_execution import _stop_pool
        process = mp.get_context('spawn').Process(target=_stalled_process)
        process.start()
        pool = Mock()
        pool._processes = {process.pid: process}
        started = time.monotonic()
        _stop_pool(pool, timeout=.1)
        elapsed = time.monotonic() - started
        process.join(timeout=1)
        self.assertLess(elapsed, 2)
        self.assertFalse(process.is_alive())
        self.assertIsNotNone(process.exitcode)
        pool.shutdown.assert_called_once_with(wait=False, cancel_futures=True)

    def test_cancelled_pool_does_not_wait_for_stalled_workers(self):
        process = Mock()
        process.is_alive.side_effect = (True, True, False)
        pool = Mock()
        pool._processes = {1: process}
        dataset = DatasetRecord('dataset', 'Набор данных', np.array([[1.0, 2.0]]))
        algorithm = AlgorithmRecord('algorithm', 'Алгоритм', 'any', {})
        with patch('src.core.results_execution.ProcessPoolExecutor', return_value=pool):
            self.assertEqual(list(execute_results([dataset], [algorithm], cancelled=lambda: True)), [])
        process.terminate.assert_called_once()
        process.kill.assert_called_once()
        self.assertEqual(process.join.call_count, 2)
        self.assertEqual(process.join.call_args_list[0].kwargs.keys(), {'timeout'})
        pool.shutdown.assert_called_once_with(wait=False, cancel_futures=True)

    def test_failed_dataset_does_not_prevent_other_pairs(self):
        dataset, algorithm = self.configs()
        missing = SavedConfig('dataset', 'missing', 'Missing', {})
        worker = ResultsWorker([missing, dataset], [algorithm])
        outcomes = []
        progress = []
        worker.resultReady.connect(outcomes.append)
        worker.progressChanged.connect(lambda done, total: progress.append((done, total)))
        worker.start()
        while worker.isRunning():
            self.app.processEvents()
            worker.wait(50)
        self.app.processEvents()
        self.assertEqual(len(outcomes), 2)
        self.assertTrue(next(x for x in outcomes if x.dataset_name == 'Missing').error)
        self.assertIsNone(next(x for x in outcomes if x.dataset_name == 'Blobs').error)
        self.assertEqual(progress[-1], (2, 2))


if __name__ == '__main__':
    unittest.main()
