"""Qt thread bridge for the spawn-safe execution service."""
from copy import deepcopy
import logging

import numpy as np
from PySide6.QtCore import QThread, Signal

from src.core.results_execution import (
    DatasetRecord, ResultRecord, _get, _config, _failure, algorithm_records,
    execute_results, materialize_dataset_cancellable,
)


class ResultsWorker(QThread):
    """Coordinate process workers and emit results on the GUI thread."""
    resultReady = Signal(object)
    progressChanged = Signal(int, int)
    preparationProgress = Signal(int, int, str)
    runFinished = Signal()

    def __init__(self, datasets, algorithms, parent=None):
        super().__init__(parent)
        self._datasets, self._algorithms = deepcopy(list(datasets)), deepcopy(list(algorithms))

    def request_cancel(self):
        self.requestInterruption()

    def run(self):
        completed = 0
        total = len(self._datasets) * len(self._algorithms)
        try:
            algorithms = algorithm_records(self._algorithms)
            datasets = []
            for prepared, config in enumerate(self._datasets):
                if self.isInterruptionRequested():
                    break
                name = _get(config, 'name')
                self.preparationProgress.emit(prepared, len(self._datasets), name)
                logging.getLogger('clustsystem.run').info('Preparing dataset: %s', name)
                materialized, error, was_cancelled = materialize_dataset_cancellable(
                    config, self.isInterruptionRequested)
                if was_cancelled or self.isInterruptionRequested():
                    break
                self.preparationProgress.emit(prepared + 1, len(self._datasets), name)
                if error is None:
                    datasets.extend(materialized)
                    continue
                ident, _, name, _ = _config(config)
                failed = DatasetRecord(ident, name, np.empty((0, 0)))
                for algorithm in algorithms:
                    self.resultReady.emit(_failure(failed, algorithm, f'Dataset unavailable: {error}'))
                    completed += 1
            if self.isInterruptionRequested():
                return
            self.progressChanged.emit(completed, total)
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

