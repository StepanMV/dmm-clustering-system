"""
CLARANS Clustering Algorithm Implementation
Стратегия кластеризации на основе алгоритма CLARANS из библиотеки pyclustering.

CLARANS (Clustering Large Applications based on RANdomized Search) —
алгоритм кластеризации на основе K-Medoids с randomized search.
В отличие от K-Means (центроиды = среднее), использует реальные точки
данных как медоиды (центры кластеров). Оптимизирует выбор медоидов
через случайный поиск соседей.
"""

import numpy as np
from pyclustering.cluster.clarans import clarans

from src.util.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager
from src.algorithms._features import strategy_features
from src.algorithms._labels import clusters_to_labels


@AlgorithmStrategiesManager.register('clarans')
class ClaransStrategy(AlgorithmStrategy):
    """Метод кластеризации с использованием CLARANS из pyclustering.

    CLARANS ищет оптимальные медоиды (реальные точки данных как центры
    кластеров) через случайный поиск. Чем больше numlocal и maxneighbor —
    тем точнее результат, но медленнее работа.
    """

    params = {
        'number_clusters': AlgorithmStrategyParam('Количество кластеров', int, 3, description='(Number clusters) Количество кластеров для выделения. Алгоритм ищет указанное количество медоидов.', min=0, step=1, max=100),
        'numlocal': AlgorithmStrategyParam('Количество локальных минимумов', int, 2, description='(Numlocal) Количество локальных минимумов для поиска (amount of iterations for solving the problem). Больше значений — лучше результат, но медленнее.', min=0, step=1, max=100),
        'maxneighbor': AlgorithmStrategyParam('Макс. количество соседей', int, 5, description='(Maxneighbor) Максимальное количество соседей для проверки за одну итерацию. Чем больше, тем ближе CLARANS к K-Medoids и тем дольше каждый поиск локального минимума.', min=0, step=1, max=100),
    }

    description = AlgorithmStrategyDescription(
        name='CLARANS', text_description='K-Medoids with randomized search (pyclustering)',
        features=strategy_features('clarans'),
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        pixels = np.asarray(pixels, dtype=np.float64)

        if pixels.shape[0] < pixels.shape[1] and pixels.shape[0] <= 10:
            pixels = pixels.T

        instance = clarans(
            data=pixels.tolist(),
            number_clusters=int(params["number_clusters"]),
            numlocal=int(params["numlocal"]),
            maxneighbor=int(params["maxneighbor"])
        )
        instance.process()
        return np.array(clusters_to_labels(instance.get_clusters()))

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)

        if points.shape[0] < points.shape[1] and points.shape[0] <= 10:
            points = points.T

        instance = clarans(
            data=points.tolist(),
            number_clusters=int(params["number_clusters"]),
            numlocal=int(params["numlocal"]),
            maxneighbor=int(params["maxneighbor"])
        )
        instance.process()
        return np.array(clusters_to_labels(instance.get_clusters()))
