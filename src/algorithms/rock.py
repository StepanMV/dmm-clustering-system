from __future__ import annotations
import numpy as np
from pyclustering.cluster.rock import rock
from src.util.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures
from src.algorithms._labels import clusters_to_labels


@AlgorithmStrategiesManager.register('rock')
class RockStrategy(AlgorithmStrategy):

    """Метод кластеризации пикселей с использованием ROCK из pyclustering.
    """

    params = {
        'eps': AlgorithmStrategyParam('Радиус соединения (порог сходства)', float, 2.0, description='(Connectivity radius (similarity threshold)) Радиус соединения (порог сходства), точки являются соседями, если дистанция между ними ниже радиуса соединения', step=0.01, max=100.0),
        'n_clusters': AlgorithmStrategyParam('Количество кластеров', int, 3, description='(Number of clusters) Определяет число кластеров, которое должно быть выделено из входного набора данных', min=0, step=1, max=100),
        'threshold': AlgorithmStrategyParam('Пороговая величина', float, 0.5, description='(Threshold) Значение, определяющее степень нормализации, которая влияет на выбор кластеров для объединения во время обработки.', step=0.01, max=1.0),
        'ccore': AlgorithmStrategyParam('Использовать C++', bool, True, description='Если истинно, тогда используется C++ часть библиотеки для обработки'),
    }

    description = AlgorithmStrategyDescription(
        name='ROCK', text_description='Иерархическая кластеризация категориальных данных по числу связей между объектами.',
        features=AlgorithmStrategyFeatures(
            category='Hierarchical',
            publication_year=2000,
            large_dataset=False,
            high_dimensional=True,
            stream_data=False,
            spatial_data=False,
            handling_noise=False,
            arbitrary_shape=True,
            sequence_independent=True,
            scalability='Intermediate',
            parameters=2,
            time_complexity='O(n² log n)',
            time_complexity_class='High',
            data_type='Discrete',
        ),
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        instance = rock(data=pixels, eps=params["eps"], number_clusters=int(params["n_clusters"]),
                        threshold=float(params["threshold"]), ccore=bool(params["ccore"]))
        instance.process()
        return np.array(clusters_to_labels(instance.get_clusters()))

    def cluster_points(self, points: np.ndarray, params: dict):
        instance = rock(data=points.tolist(), eps=params["eps"], number_clusters=int(params["n_clusters"]),
                        threshold=float(params["threshold"]), ccore=bool(params["ccore"]))
        instance.process()
        x = instance.get_clusters()
        return np.array(clusters_to_labels(x))

