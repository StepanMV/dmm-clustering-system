from __future__ import annotations
import numpy as np
from sklearn.cluster import DBSCAN
from src.util.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures


@AlgorithmStrategiesManager.register('dbscan_sk')
class SklearnDbscanStrategy(AlgorithmStrategy):

    params = {
        'eps': AlgorithmStrategyParam('Максимальное расстояние между объектами', float, 0.5, description='Максимальное расстояние между двумя объектами выборки, при котором один из них считается соседом другого.', min=0, step=0.01, max=100.0),
        'min_samples': AlgorithmStrategyParam('Минимальное количество объектов', int, 5, description='Минимальное количество объектов в окрестности для того, чтобы точка считалась ядром.', min=0, step=1, max=100),
        'metric': AlgorithmStrategyParam('Метрика', str, 'euclidean', description='Метрика для расчета расстояния между объектами. Выбор: euclidean, manhattan, chebyshev, etc.', choices=['euclidean', 'manhattan', 'chebyshev']),
        'algorithm': AlgorithmStrategyParam('Алгоритм', str, 'auto', description='Алгоритм вычисления расстояний: auto, ball_tree, kd_tree, brute.', choices=['auto', 'ball_tree', 'kd_tree', 'brute']),
        'leaf_size': AlgorithmStrategyParam('Размер листа', int, 30, description='Параметр, влияющий на скорость построения и запросов к дереву.', min=0, step=1, max=100),
        'p': AlgorithmStrategyParam('Степень Minkowski', float, 2.0, description='Степень для метрики Minkowski.', step=0.01, max=100.0),
        'n_jobs': AlgorithmStrategyParam('Количество потоков', int, 1, description='Число потоков для выполнения задачи (-1 для использования всех доступных).', min=-1, step=1, max=256),
    }

    description = AlgorithmStrategyDescription(
        name='DBSCAN (SKLearn)', text_description='Плотностная кластеризация, выделяющая области высокой плотности и шумовые точки.',
        features=AlgorithmStrategyFeatures(
            category='Density',
            publication_year=1996,
            large_dataset=True,
            high_dimensional=False,
            stream_data=False,
            spatial_data=True,
            handling_noise=False,
            arbitrary_shape=True,
            sequence_independent=True,
            scalability='Intermediate',
            parameters=2,
            time_complexity='O(n log n)',
            time_complexity_class='Intermediate',
            data_type='Numerical',
        ),
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        model = DBSCAN(eps=params["eps"], min_samples=params["min_samples"], metric=params["metric"], algorithm=params["algorithm"],
        leaf_size=params["leaf_size"], p=params["p"], n_jobs=params["n_jobs"])
        return model.fit_predict(pixels)

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        model = DBSCAN(eps=params["eps"], min_samples=params["min_samples"], metric=params["metric"], algorithm=params["algorithm"],
        leaf_size=params["leaf_size"], p=params["p"], n_jobs=params["n_jobs"])
        return model.fit_predict(points)

