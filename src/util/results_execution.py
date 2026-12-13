"""Spawn-safe, non-UI results execution backend."""
from __future__ import annotations
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
from dataclasses import dataclass
import logging
import multiprocessing as mp
import os
from queue import Empty
from time import monotonic
from typing import Any, Iterable, Iterator
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage
from src.ui.main_window.image_dataset import IMAGE_ID, decode_image
from src.util.generation_strategy_manager import GenerationStrategiesManager, MERGED_DATASET_ID, generate_merged_dataset

@dataclass(frozen=True)
class DatasetRecord:
    dataset_id: str
    dataset_name: str
    points: np.ndarray
    labels: np.ndarray | None = None
    image_shape: tuple[int, int] | None = None

@dataclass(frozen=True)
class AlgorithmRecord:
    algorithm_id: str
    algorithm_name: str
    strategy_id: str
    parameters: dict[str, Any]

@dataclass(frozen=True)
class ResultRecord:
    dataset_id: str
    dataset_name: str
    algorithm_id: str
    algorithm_name: str
    points: np.ndarray
    labels: np.ndarray | None
    accuracy: float | None
    image_shape: tuple[int, int] | None
    error: str | None

def _get(config, name):
    return config[name] if isinstance(config, dict) else getattr(config, name)

def _config(config):
    values = tuple(_get(config, key) for key in ('id', 'definition_id', 'name', 'parameters'))
    if not all(isinstance(x, str) and x for x in values[:3]) or not isinstance(values[3], dict):
        raise ValueError('A configuration requires non-empty id, definition_id, name and dictionary parameters')
    return *values[:3], deepcopy(values[3])

def _points(points):
    result = np.asarray(points)
    if result.ndim != 2 or not result.shape[0] or not result.shape[1] or not np.issubdtype(result.dtype, np.number):
        raise ValueError('Dataset points must be a non-empty numeric (samples, features) array')
    result = np.ascontiguousarray(result, dtype=float)
    if not np.isfinite(result).all(): raise ValueError('Dataset points must be finite')
    return result

def _truth(labels, size):
    if labels is None: return None
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != size: raise ValueError('Dataset labels must have one entry per point')
    return np.ascontiguousarray(labels)

def _image(parameters):
    image = decode_image(parameters.get('data')).convertToFormat(QImage.Format.Format_RGB888) # QImage.Format_RGB888
    h, w = image.height(), image.width()
    rows = np.frombuffer(image.bits().tobytes(), dtype=np.uint8).reshape(h, image.bytesPerLine())
    return np.ascontiguousarray(rows[:, :w * 3].reshape(-1, 3), dtype=float), (h, w)

def materialize_datasets(datasets: Iterable[Any]) -> list[DatasetRecord]:
    """Generate full configured datasets once; images decode into RGB point rows."""
    import src.generation # registration side effect
    answer = []
    for config in datasets:
        ident, kind, name, parameters = _config(config)
        if kind == IMAGE_ID: points, shape, labels = *_image(parameters), None
        elif kind == MERGED_DATASET_ID:
            generated = generate_merged_dataset(parameters); points, labels, shape = generated.points, generated.labels, None
        else:
            try: generated = GenerationStrategiesManager.create(kind).generate(parameters)
            except KeyError as error: raise ValueError(f'Unknown dataset generator: {kind}') from error
            points, labels, shape = generated.points, generated.labels, None
        points = _points(points); answer.append(DatasetRecord(ident, name, points, _truth(labels, len(points)), shape))
    return answer


def _materialize_dataset_process(config, result_queue):
    """Materialize one dataset in a child process so an unresponsive generator can be stopped."""
    try:
        result_queue.put((True, materialize_datasets([config])))
    except BaseException as error:
        result_queue.put((False, f'{type(error).__name__}: {error}'))


def materialize_dataset_cancellable(config, cancelled, *, poll_interval=.1):
    """Return ``(datasets, error, was_cancelled)`` without blocking cancellation.

    Dataset generators are third-party code and some may not provide cooperative
    cancellation.  Isolating each materialization lets the coordinator terminate
    the child process instead of leaving the application close action waiting for
    a generator indefinitely.
    """
    context = mp.get_context('spawn')
    result_queue = context.Queue(maxsize=1)
    process = context.Process(target=_materialize_dataset_process, args=(config, result_queue))
    started = False
    try:
        process.start()
        started = True
        while True:
            if cancelled():
                return [], None, True
            try:
                succeeded, value = result_queue.get(timeout=poll_interval)
            except Empty:
                if not process.is_alive():
                    return [], f'Dataset worker exited with code {process.exitcode}', False
                continue
            return (value, None, False) if succeeded else ([], value, False)
    except Exception as error:
        return [], f'{type(error).__name__}: {error}', False
    finally:
        if started:
            _stop_process(process)
        result_queue.close()
        result_queue.join_thread()

def algorithm_records(algorithms: Iterable[Any]) -> list[AlgorithmRecord]:
    result = []
    for config in algorithms:
        ident, strategy, name, parameters = _config(config)
        result.append(AlgorithmRecord(ident, name, strategy, parameters))
    return result

def hungarian_accuracy(truth, predicted) -> float | None:
    """Optimal label matching accuracy. Noise labels, including -1, are matched too."""
    if truth is None or predicted is None: return None
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    if truth.ndim != 1 or predicted.ndim != 1 or len(truth) != len(predicted): raise ValueError('Labels must be aligned vectors')
    if not len(truth): return None
    from scipy.optimize import linear_sum_assignment
    _, a = np.unique(truth, return_inverse=True); _, b = np.unique(predicted, return_inverse=True)
    counts = np.zeros((a.max()+1, b.max()+1), dtype=int); np.add.at(counts, (a, b), 1)
    rows, columns = linear_sum_assignment(counts, maximize=True)
    return float(counts[rows, columns].sum() / len(a))

def _labels(value, length):
    value = np.asarray(value)
    if value.ndim != 1 or len(value) != length: raise ValueError('Algorithm output must contain one label per input point')
    if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all(): raise ValueError('Algorithm labels must be finite')
    return np.ascontiguousarray(value)

def _run_one(dataset: DatasetRecord, algorithm: AlgorithmRecord) -> ResultRecord:
    try:
        import src.algorithms # registry side effect in each spawned worker
        from src.util.algorithm_strategy_manager import AlgorithmStrategiesManager
        from threadpoolctl import threadpool_limits
        strategy = AlgorithmStrategiesManager.create(algorithm.strategy_id)
        with threadpool_limits(limits=1):
            output = strategy.cluster_image(dataset.points, deepcopy(algorithm.parameters)) if dataset.image_shape else strategy.cluster_points(dataset.points, deepcopy(algorithm.parameters))
        labels = _labels(output, len(dataset.points))
        return ResultRecord(dataset.dataset_id, dataset.dataset_name, algorithm.algorithm_id, algorithm.algorithm_name, dataset.points, labels, hungarian_accuracy(dataset.labels, labels), dataset.image_shape, None)
    except Exception as error:
        return ResultRecord(dataset.dataset_id, dataset.dataset_name, algorithm.algorithm_id, algorithm.algorithm_name, dataset.points, None, None, dataset.image_shape, f'{type(error).__name__}: {error}')

def _failure(dataset, algorithm, error):
    return ResultRecord(dataset.dataset_id, dataset.dataset_name, algorithm.algorithm_id,
                        algorithm.algorithm_name, dataset.points, None, None,
                        dataset.image_shape, str(error))


def _join_bounded(processes, timeout):
    """Join a group within one shared deadline, not one timeout per child."""
    deadline = monotonic() + timeout
    for process in processes:
        process.join(timeout=max(0, deadline - monotonic()))


def _stop_process(process, *, timeout=.5):
    """Stop one known child without allowing a stalled join to block forever."""
    if process.is_alive():
        process.terminate()
    process.join(timeout=timeout)
    if process.is_alive():
        kill = getattr(process, 'kill', None)
        (kill or process.terminate)()
        process.join(timeout=timeout)


def _stop_pool(pool, *, timeout=.5):
    """Boundedly terminate and reap only child processes owned by ``pool``.

    Python 3.14 provides ``terminate_workers`` and ``kill_workers``, but both
    complete executor shutdown synchronously.  Direct process handling keeps the
    GUI coordinator responsive on every supported Python version.  A bounded
    terminate/join pass is followed by kill/join for workers that ignored the
    gentler signal; executor queue cleanup never waits for them.
    """
    processes = list(getattr(pool, '_processes', {}).values())
    for process in processes:
        if process.is_alive():
            process.terminate()
    _join_bounded(processes, timeout)
    survivors = [process for process in processes if process.is_alive()]
    for process in survivors:
        kill = getattr(process, 'kill', None)
        (kill or process.terminate)()
    _join_bounded(survivors, timeout)
    pool.shutdown(wait=False, cancel_futures=True)


def execute_results(datasets, algorithms, *, max_workers=None, max_pending=None, cancelled=None):
    """Run a bounded, spawned pool and report failures per dataset/algorithm pair."""
    datasets, algorithms = list(datasets), list(algorithms)
    if not all(isinstance(x, DatasetRecord) for x in datasets):
        datasets = materialize_datasets(datasets)
    if not all(isinstance(x, AlgorithmRecord) for x in algorithms):
        algorithms = algorithm_records(algorithms)
    if not datasets or not algorithms:
        return
    workers = max_workers if max_workers is not None else (os.cpu_count() or 1)
    workers = min(workers, len(datasets) * len(algorithms), 61 if os.name == 'nt' else workers)
    if workers < 1:
        raise ValueError('max_workers must be positive')
    limit = max_pending if max_pending is not None else 2 * workers
    if limit < 1:
        raise ValueError('max_pending must be positive')
    tasks = iter((d, a) for d in datasets for a in algorithms)
    pending = {}
    pool = None
    exhausted = False
    try:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'))
        while pending or not exhausted:
            if cancelled and cancelled():
                break
            while not exhausted and len(pending) < limit:
                try:
                    pair = next(tasks)
                except StopIteration:
                    exhausted = True
                    break
                try:
                    pending[pool.submit(_run_one, *pair)] = pair
                except Exception as error:
                    yield _failure(*pair, f'Worker unavailable: {error}')
                    for dataset, algorithm in pending.values():
                        yield _failure(dataset, algorithm, f'Worker unavailable: {error}')
                    pending.clear()
                    for dataset, algorithm in tasks:
                        yield _failure(dataset, algorithm, f'Worker unavailable: {error}')
                    return
            if pending:
                done, _ = wait(pending, timeout=.2, return_when=FIRST_COMPLETED)
                for future in done:
                    dataset, algorithm = pending.pop(future)
                    try:
                        yield future.result()
                    except Exception as error:
                        yield _failure(dataset, algorithm, f'Worker failed: {error}')
    except Exception as error:
        for dataset, algorithm in pending.values():
            yield _failure(dataset, algorithm, f'Worker unavailable: {error}')
        for dataset, algorithm in tasks:
            yield _failure(dataset, algorithm, f'Worker unavailable: {error}')
    finally:
        if pool is not None:
            if cancelled and cancelled():
                # Child algorithms may be stalled in third-party/native code.  The
                # coordinator owns them, so it stops and reaps them before ending.
                _stop_pool(pool)
            else:
                pool.shutdown(wait=True, cancel_futures=True)


class ResultsWorker(QThread):
    """Coordinate process workers and emit results on the GUI thread."""
    resultReady = Signal(object)
    progressChanged = Signal(int, int)
    runFinished = Signal()

    def __init__(self, datasets, algorithms, parent=None):
        super().__init__(parent)
        self._datasets, self._algorithms = deepcopy(list(datasets)), deepcopy(list(algorithms))

    def request_cancel(self):
        self.requestInterruption()

    def run(self):
        completed = 0
        total = len(self._datasets) * len(self._algorithms)
        self.progressChanged.emit(0, total)
        try:
            algorithms = algorithm_records(self._algorithms)
            datasets = []
            for config in self._datasets:
                if self.isInterruptionRequested():
                    break
                logging.getLogger('clustsystem.run').info('Preparing dataset: %s', _get(config, 'name'))
                materialized, error, was_cancelled = materialize_dataset_cancellable(
                    config, self.isInterruptionRequested)
                if was_cancelled or self.isInterruptionRequested():
                    break
                if error is None:
                    datasets.extend(materialized)
                    continue
                ident, _, name, _ = _config(config)
                failed = DatasetRecord(ident, name, np.empty((0, 0)))
                for algorithm in algorithms:
                    self.resultReady.emit(_failure(failed, algorithm, f'Dataset unavailable: {error}'))
                    completed += 1
                    self.progressChanged.emit(completed, total)
            if self.isInterruptionRequested():
                return
            for result in execute_results(datasets, algorithms, cancelled=self.isInterruptionRequested):
                self.resultReady.emit(result)
                completed += 1
                self.progressChanged.emit(completed, total)
        except Exception as error:
            logging.getLogger('clustsystem.run').exception('Unexpected clustering run error')
            # Unexpected setup failures still produce one visible outcome per pair.
            for config in self._datasets:
                for algorithm in self._algorithms:
                    self.resultReady.emit(ResultRecord(_get(config, 'id'), _get(config, 'name'),
                        _get(algorithm, 'id'), _get(algorithm, 'name'), np.empty((0, 0)),
                        None, None, None, f'Run failed: {error}'))
                    completed += 1
                    self.progressChanged.emit(min(completed, total), total)
        finally:
            self.runFinished.emit()

__all__ = ['AlgorithmRecord', 'DatasetRecord', 'ResultRecord', 'ResultsWorker', 'algorithm_records', 'execute_results', 'hungarian_accuracy', 'materialize_dataset_cancellable', 'materialize_datasets']
