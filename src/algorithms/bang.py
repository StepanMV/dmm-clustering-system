from __future__ import annotations
import numpy as np
from pyclustering.cluster.bang import bang
from src.util.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager
from src.algorithms._features import strategy_features
from src.algorithms._labels import clusters_to_labels


@AlgorithmStrategiesManager.register('bang')
class BangStrategy(AlgorithmStrategy):
    params = {
        'levels': AlgorithmStrategyParam('Количество уровней', int, 15, description='Количество уровней в иерархии BANG.', min=0, step=1, max=100),
    }

    description = AlgorithmStrategyDescription(
        name='BANG', text_description='',
        features=strategy_features('bang'),
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        # Создание и настройка объекта BANG
        bang_instance = bang(data=pixels, 
                             levels=params["levels"])
        
        # Выполнение кластеризации
        bang_instance.process()
        
        # Получение меток кластеров
        clusters = bang_instance.get_clusters()
        
        # Преобразование кластеров в метки
        return np.array(clusters_to_labels(clusters))

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        # Создание и настройка объекта BANG
        bang_instance = bang(data=points, 
                             levels=params["levels"])
        
        # Выполнение кластеризации
        bang_instance.process()
        
        # Получение меток кластеров
        clusters = bang_instance.get_clusters()
        
        # Преобразование кластеров в метки
        return np.array(clusters_to_labels(clusters))

