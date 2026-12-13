from __future__ import annotations
import numpy as np
from pyclustering.cluster.bang import bang
from src.core.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures
from src.algorithms._labels import clusters_to_labels


@AlgorithmStrategiesManager.register('bang')
class BangStrategy(AlgorithmStrategy):
    params = {
        'levels': AlgorithmStrategyParam('Количество уровней', int, 15, description='Количество уровней в иерархии BANG.', min=0, step=1, max=100),
    }

    description = AlgorithmStrategyDescription(
        name='BANG', text_description='Иерархический сеточный алгоритм, рекурсивно разбивающий пространство на плотные области.',
        features=AlgorithmStrategyFeatures(
            category='Grid',
            publication_year=1997,
            large_dataset=True,
            high_dimensional=True,
            stream_data=False,
            spatial_data=True,
            handling_noise=True,
            arbitrary_shape=False,
            sequence_independent=True,
            scalability='Low',
            parameters=2,
            time_complexity='O(n)',
            time_complexity_class='Low',
            data_type='Numerical',
        ),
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

