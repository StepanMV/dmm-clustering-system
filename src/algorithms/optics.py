from __future__ import annotations
import numpy as np
from sklearn.cluster import OPTICS
from src.util.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures


@AlgorithmStrategiesManager.register('optics_sk')
class SklearnOpticsStrategy(AlgorithmStrategy):

    params = {
        'min_samples': AlgorithmStrategyParam('Минимальное количество объектов', int, 5, description='Минимальное количество объектов в окрестности для формирования кластера.', min=0, step=1, max=100),
        'max_eps': AlgorithmStrategyParam('Максимальное расстояние', float, float('inf'), description='Максимальное расстояние между двумя объектами для включения в один кластер.', min=0, step=0.01),
        'metric': AlgorithmStrategyParam('Метрика', str, 'minkowski', description='Метрика для расчета расстояния между объектами.', choices=['euclidean', 'manhattan', 'minkowski']),
        'p': AlgorithmStrategyParam('Степень Minkowski', float, 2.0, description='Степень для метрики Minkowski.', step=0.01, max=100.0),
        'cluster_method': AlgorithmStrategyParam('Метод кластеризации', str, 'xi', description='Метод: dbscan или xi.', choices=['xi', 'dbscan']),
        'eps': AlgorithmStrategyParam('Пороговое значение для кластеризации', float, float('inf'), description='Максимальное расстояние между соседями для образования кластера.', min=0, step=0.01),
        'xi': AlgorithmStrategyParam('Порог для метода xi', float, 0.05, description='Уровень значимости для метода xi.', min=0, step=0.01, max=1.0),
        'predecessor_correction': AlgorithmStrategyParam('Коррекция предшественников', bool, True, description='Корректировать предшественников для метода xi.'),
        'min_cluster_size': AlgorithmStrategyParam('Минимальный размер кластера', float, 5, description='Минимальное число объектов в кластере.', min=0, step=0.01, max=100.0),
        'algorithm': AlgorithmStrategyParam('Алгоритм', str, 'auto', description='Алгоритм вычисления расстояний: auto, ball_tree, kd_tree, brute.', choices=['auto', 'ball_tree', 'kd_tree', 'brute']),
        'leaf_size': AlgorithmStrategyParam('Размер листа', int, 30, description='Размер листа, влияющий на производительность.', min=0, step=1, max=100),
        'n_jobs': AlgorithmStrategyParam('Количество потоков', int, 1, description='Число потоков для выполнения задачи (-1 для использования всех доступных).', min=-1, step=1, max=256),
    }

    description = AlgorithmStrategyDescription(
        name='OPTICS (SKLearn)', text_description='Плотностная кластеризация с упорядочиванием точек для кластеров различной плотности.',
        features=AlgorithmStrategyFeatures(
            category='Density',
            publication_year=1999,
            large_dataset=True,
            high_dimensional=False,
            stream_data=False,
            spatial_data=True,
            handling_noise=True,
            arbitrary_shape=True,
            sequence_independent=True,
            scalability='Intermediate',
            parameters=2,
            time_complexity='O(n²)',
            time_complexity_class='High',
            data_type='Numerical',
        ),
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        model = OPTICS(min_samples=params["min_samples"], max_eps=params["max_eps"], metric=params["metric"],
                       p=params["p"], cluster_method=params["cluster_method"], eps=params["eps"], xi=params["xi"], 
                       predecessor_correction=params["predecessor_correction"], min_cluster_size=params["min_cluster_size"], 
                       algorithm=params["algorithm"], leaf_size=params["leaf_size"], n_jobs=params["n_jobs"])
        return model.fit_predict(pixels)

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        model = OPTICS(min_samples=params["min_samples"], max_eps=params["max_eps"], metric=params["metric"],
                       p=params["p"], cluster_method=params["cluster_method"], eps=params["eps"], xi=params["xi"], 
                       predecessor_correction=params["predecessor_correction"], min_cluster_size=params["min_cluster_size"], 
                       algorithm=params["algorithm"], leaf_size=params["leaf_size"], n_jobs=params["n_jobs"])
        return model.fit_predict(points)

