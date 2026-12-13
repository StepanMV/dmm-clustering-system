"""Robust Single-Linkage clustering based on mutual reachability and an MST."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.util.feature_validation import positive_integer, positive_real

from src.core.algorithm_strategy_manager import (
    AlgorithmStrategy,
    AlgorithmStrategyDescription,
    AlgorithmStrategyFeatures,
    AlgorithmStrategyParam,
    AlgorithmStrategiesManager,
)


@AlgorithmStrategiesManager.register('robust_single_linkage')
class RobustSingleLinkageStrategy(AlgorithmStrategy):
    """Robust single-linkage using mutual-reachability distances."""

    params = {
        'k': AlgorithmStrategyParam(
            'Число соседей (k)', int, 5,
            description='Число соседей для оценки локальной плотности.',
            min=1, max=200, step=1,
        ),
        'alpha': AlgorithmStrategyParam(
            'Коэффициент масштабирования (alpha)', float, 1.4142135623730951,
            description='Коэффициент масштабирования расстояния достижимости.',
            min=0.0001, max=100, step=0.01,
        ),
        'cut': AlgorithmStrategyParam(
            'Порог обрезки (cut)', float, 0.4,
            description='Рёбра минимального остовного дерева выше порога удаляются.',
            min=0, max=100, step=0.01,
        ),
        'gamma': AlgorithmStrategyParam(
            'Минимальный размер кластера', int, 0,
            description='Компоненты меньше этого размера получают метку шума -1; ноль отключает фильтрацию.',
            min=0, max=2000, step=1,
        ),
        'metric': AlgorithmStrategyParam(
            'Метрика расстояния', str, 'euclidean',
            description='Метрика для вычисления расстояний между объектами.',
            choices=['euclidean', 'manhattan', 'cosine', 'chebyshev'],
        ),
        'normalize': AlgorithmStrategyParam(
            'Нормализация данных', bool, True,
            description='Стандартизировать признаки перед вычислением расстояний.',
        ),
    }

    description = AlgorithmStrategyDescription(
        name='Robust Single-Linkage',
        text_description='Робастная иерархическая кластеризация на основе взаимной достижимости и минимального остовного дерева.',
        features=AlgorithmStrategyFeatures(
            category='Hierarchical',
            publication_year=2010,
            large_dataset=False,
            high_dimensional=False,
            stream_data=False,
            spatial_data=True,
            handling_noise=True,
            arbitrary_shape=True,
            sequence_independent=True,
            scalability='Low',
            parameters=4,
            time_complexity='O(n²)',
            time_complexity_class='High',
            data_type='Numerical',
        ),
    )

    @staticmethod
    def _mutual_reachability(features, k, alpha, metric):
        n_samples = len(features)
        neighbors = NearestNeighbors(
            n_neighbors=min(k + 1, n_samples), metric=metric,
        ).fit(features)
        distances, _ = neighbors.kneighbors(features)
        core = distances[:, min(k, distances.shape[1] - 1)]
        distances = pairwise_distances(features, metric=metric) / alpha
        return np.maximum(np.maximum(core[:, None], core[None, :]), distances)

    @staticmethod
    def _labels(distance_matrix, cut, gamma):
        n_samples = len(distance_matrix)
        if n_samples == 0:
            return np.empty(0, dtype=np.int32)
        # Sparse graphs treat zero weights as absent edges. Preserve links
        # between identical points, then compare original weights to the cut.
        graph_weights = np.maximum(distance_matrix, np.finfo(float).tiny)
        np.fill_diagonal(graph_weights, 0.0)
        mst = minimum_spanning_tree(csr_matrix(graph_weights))
        rows, columns = mst.nonzero()
        weights = distance_matrix[rows, columns]
        keep = weights <= cut
        graph = csr_matrix((np.ones(int(keep.sum())), (rows[keep], columns[keep])), shape=mst.shape)
        count, labels = connected_components(graph, directed=False, return_labels=True)
        if gamma <= 0:
            return labels.astype(np.int32)
        result = np.full(n_samples, -1, dtype=np.int32)
        next_label = 0
        for component in range(count):
            mask = labels == component
            if int(mask.sum()) >= gamma:
                result[mask] = next_label
                next_label += 1
        return result

    def _cluster(self, data, params):
        features = np.asarray(data, dtype=np.float64)
        if features.ndim != 2 or not features.size or not np.isfinite(features).all():
            raise ValueError('Ожидается непустой конечный массив (n_samples, n_features).')
        positive_integer('k', params['k'])
        positive_integer('gamma', params['gamma'], allow_zero=True)
        positive_real('alpha', params['alpha'])
        positive_real('cut', params['cut'], allow_zero=True)
        k = int(params['k'])
        alpha = float(params['alpha'])
        cut = float(params['cut'])
        gamma = int(params['gamma'])
        if k < 1 or alpha <= 0 or cut < 0 or gamma < 0:
            raise ValueError('Параметры k, alpha, cut и gamma должны быть неотрицательными, k и alpha положительны.')
        if len(features) == 1:
            return np.zeros(1, dtype=np.int32) if gamma <= 1 else np.full(1, -1, dtype=np.int32)
        if params['normalize']:
            features = StandardScaler().fit_transform(features)
        distances = self._mutual_reachability(features, k, alpha, params['metric'])
        return self._labels(distances, cut, gamma)

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        return self._cluster(points, params)

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        pixels = np.asarray(pixels, dtype=np.float64)
        if pixels.ndim != 2:
            raise ValueError('Пиксели должны иметь форму (n_samples, n_features).')
        if len(pixels) <= 1000:
            return self._cluster(pixels, params)
        rng = np.random.default_rng(42)
        indices = rng.choice(len(pixels), 1000, replace=False)
        sample_labels = self._cluster(pixels[indices], params)
        valid = sample_labels >= 0
        if not valid.any():
            return np.full(len(pixels), -1, dtype=np.int32)
        classifier = KNeighborsClassifier(n_neighbors=min(3, int(valid.sum())), weights='distance')
        classifier.fit(pixels[indices][valid], sample_labels[valid])
        return classifier.predict(pixels).astype(np.int32)


# Explicit alias for callers that imported the old class name.
ConcreteStrategyRobustSingleLinkage = RobustSingleLinkageStrategy
