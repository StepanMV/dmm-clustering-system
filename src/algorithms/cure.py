from __future__ import annotations
import numpy as np
from pyclustering.cluster.cure import cure
from src.core.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures
from src.algorithms._labels import clusters_to_labels


@AlgorithmStrategiesManager.register('cure')
class CureStrategy(AlgorithmStrategy):

    """Метод кластеризации пикселей с использованием CURE из pyclustering.
    """

    params = {
        'n_clusters': AlgorithmStrategyParam('Количество выделенных кластеров', int, 50, description='(Number of allocated clusters) Количество кластеров для выделения', min=0, step=1, max=100),
        'number_represent_points': AlgorithmStrategyParam('Количество репрезентативных точек', int, 5, description='(Number of representative points) Количество репрезентативных точек для каждого кластера', min=0, step=1, max=100),
        'compression': AlgorithmStrategyParam('Сжатие', float, 0.5, description='(Compression) Коэффициент определяет уровень уменьшения количества точек представления по отношению к среднему значению вновь созданного кластера после объединения на каждом шаге. Обычно находится в диапазоне от 0 до 1', step=0.01, max=1),
        'ccore': AlgorithmStrategyParam('Использовать C++', bool, True, description='Если истинно, тогда используется C++ часть библиотеки для обработки'),
    }

    description = AlgorithmStrategyDescription(
        name='CURE', text_description='Иерархическая кластеризация с репрезентативными точками и уменьшением влияния выбросов.',
        features=AlgorithmStrategyFeatures(
            category='Hierarchical',
            publication_year=1998,
            large_dataset=True,
            high_dimensional=True,
            stream_data=False,
            spatial_data=False,
            handling_noise=True,
            arbitrary_shape=True,
            sequence_independent=True,
            scalability='High',
            parameters=2,
            time_complexity='O(n² log n)',
            time_complexity_class='High',
            data_type='Numerical',
        ),
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        instance = cure(data=pixels, number_cluster=int(params["n_clusters"]),
                        number_represent_points=int(params["number_represent_points"]),
                        compression=float(params["compression"]), ccore=bool(params["ccore"]))
        instance.process()
        return np.array(clusters_to_labels(instance.get_clusters()))

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        instance = cure(data=points.tolist(), number_cluster=int(params["n_clusters"]),
                        number_represent_points=int(params["number_represent_points"]),
                        compression=float(params["compression"]), ccore=bool(params["ccore"]))
        instance.process()
        return np.array(clusters_to_labels(instance.get_clusters()))

