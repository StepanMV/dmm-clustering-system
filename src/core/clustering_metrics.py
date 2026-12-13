"""Safe result adapter for the project's existing clustering metrics.

Metric definitions live in ``src.util.analysis_algorithms``. Noise is excluded
here, and undefined values are represented by None for cards and logging.
"""
from __future__ import annotations

import numpy as np

from src.util import analysis_algorithms as analysis


def _finite_metric(calculate):
    try:
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            value = float(calculate())
        return value if np.isfinite(value) else None
    except (ArithmeticError, ValueError):
        return None


def _davies_bouldin(clusters):
    """Aggregate the existing pairwise DB function: mean of worst peers."""
    return np.mean([
        max(analysis.compute_pairwise_davies_bouldin(clusters, i, j, 2, 1)
            for j in range(len(clusters)) if j != i)
        for i in range(len(clusters))
    ])


def compute_clustering_metrics(points, labels) -> dict[str, float | None]:
    """Evaluate full-data metrics; return None for undefined clusterings.

    The existing Dunn implementations are quadratic and may allocate pairwise
    distance matrices. Computation stays in the cancellable clustering process,
    never on the GUI thread.
    """
    points = np.asarray(points, dtype=float)
    labels = np.asarray(labels)
    if points.ndim != 2 or len(points) == 0:
        raise ValueError('points must be a non-empty (samples, features) array')
    if labels.ndim != 1 or len(labels) != len(points):
        raise ValueError('labels must contain one value per point')
    if not np.isfinite(points).all():
        raise ValueError('points must be finite')
    answer = dict.fromkeys(('dunn_index', 'dunn_index_mean', 'davies_bouldin_index'))
    non_noise = labels != -1
    clusters = analysis.converter_to_c(points[non_noise], labels[non_noise])
    if len(clusters) < 2:
        return answer
    answer['dunn_index'] = _finite_metric(lambda: analysis.dunn_index(clusters))
    answer['dunn_index_mean'] = _finite_metric(lambda: analysis.dunn_index_mean(clusters))
    answer['davies_bouldin_index'] = _finite_metric(lambda: _davies_bouldin(clusters))
    return answer


__all__ = ['compute_clustering_metrics']
