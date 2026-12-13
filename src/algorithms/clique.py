"""
CLIQUE Clustering Algorithm Implementation
Стратегия кластеризации на основе алгоритма CLIQUE из библиотеки pyclustering.

CLIQUE (CLustering In QUEst) — density-based grid-алгоритм кластеризации.
Данные разбиваются на grid-ячейки по каждому измерению, плотные ячейки
объединяются в кластеры, точки в разреженных ячейках помечаются как шум (-1).
"""

import numpy as np
from pyclustering.cluster.clique import clique

from src.util.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures


@AlgorithmStrategiesManager.register('clique')
class CliqueStrategy(AlgorithmStrategy):
    """Метод кластеризации с использованием CLIQUE из pyclustering.

    CLIQUE разбивает пространство на grid-ячейки и объединяет плотные
    смежные ячейки в кластеры. Точки в разреженных ячейках помечаются как шум.
    """

    params = {
        'amount_intervals': AlgorithmStrategyParam('Количество интервалов', int, 5, description='(Amount intervals) Количество интервалов в каждом измерении, определяет количество блоков сетки CLIQUE. Больше интервалов — мельче сетка, больше кластеров, меньше шума.', min=0, step=1, max=100),
        'density_threshold': AlgorithmStrategyParam('Порог плотности', int, 10, description='(Density threshold) Минимальное количество точек в блоке сетки, чтобы точки не считались выбросами (шумом). Больше порог — больше точек помечаются как шум.', min=0, step=1, max=100),
        'ccore': AlgorithmStrategyParam('Использовать C++', bool, True, description='Если истинно, тогда используется C++ часть библиотеки для обработки. Автоматически отключается, если C++ ядро недоступно.'),
    }

    description = AlgorithmStrategyDescription(
        name='CLIQUE', text_description='Сеточная плотностная кластеризация с поиском плотных подпространств из pyclustering.',
        features=AlgorithmStrategyFeatures(
            category='Grid',
            publication_year=1998,
            large_dataset=True,
            high_dimensional=True,
            stream_data=False,
            spatial_data=True,
            handling_noise=True,
            arbitrary_shape=True,
            sequence_independent=True,
            scalability='High',
            parameters=2,
            time_complexity='O(n + k²)',
            time_complexity_class='Low',
            data_type='Numerical',
        ),
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        pixels = np.asarray(pixels, dtype=np.float64)

        if pixels.shape[0] < pixels.shape[1] and pixels.shape[0] <= 10:
            pixels = pixels.T

        instance = clique(
            data=pixels.tolist(),
            amount_intervals=int(params["amount_intervals"]),
            density_threshold=int(params["density_threshold"]),
            ccore=bool(params["ccore"])
        )
        instance.process()
        return self._clusters_and_noise_to_labels(
            instance.get_clusters(),
            instance.get_noise(),
            len(pixels)
        )

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)

        if points.shape[0] < points.shape[1] and points.shape[0] <= 10:
            points = points.T

        instance = clique(
            data=points.tolist(),
            amount_intervals=int(params["amount_intervals"]),
            density_threshold=int(params["density_threshold"]),
            ccore=bool(params["ccore"])
        )
        instance.process()
        return self._clusters_and_noise_to_labels(
            instance.get_clusters(),
            instance.get_noise(),
            len(points)
        )

    def _clusters_and_noise_to_labels(self, clusters, noise, size) -> np.ndarray:
        """Преобразует кластеры и шум из CLIQUE в массив меток.

        Точки шума получают метку -1 (как в DBSCAN).
        """
        labels = np.full(size, -1, dtype=int)
        for cluster_idx, cluster in enumerate(clusters):
            for i in cluster:
                labels[i] = cluster_idx
        return labels
