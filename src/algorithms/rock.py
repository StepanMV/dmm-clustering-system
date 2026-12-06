from __future__ import annotations
import numpy as np
from pyclustering.cluster.rock import rock
from src.util.strategy_manager import Strategy, StrategyParam, StrategyDescription, StrategiesManager
from src.algorithms._features import strategy_features
from src.algorithms._labels import clusters_to_labels


@StrategiesManager.register('rock')
class RockStrategy(Strategy):

    """Метод кластеризации пикселей с использованием ROCK из pyclustering.
    """

    params = {
        'eps': StrategyParam('Радиус соединения (порог сходства)', float, 2.0, description='(Connectivity radius (similarity threshold)) Радиус соединения (порог сходства), точки являются соседями, если дистанция между ними ниже радиуса соединения', step=0.01, max=100.0),
        'n_clusters': StrategyParam('Количество кластеров', int, 3, description='(Number of clusters) Определяет число кластеров, которое должно быть выделено из входного набора данных', min=0, step=1, max=1000),
        'threshold': StrategyParam('Пороговая величина', float, 0.5, description='(Threshold) Значение, определяющее степень нормализации, которая влияет на выбор кластеров для объединения во время обработки.', step=0.01, max=1.0),
        'ccore': StrategyParam('Использовать C++', bool, True, description='Если истинно, тогда используется C++ часть библиотеки для обработки'),
    }

    description = StrategyDescription(
        name='ROCK', text_description='',
        features=strategy_features('rock'),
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

