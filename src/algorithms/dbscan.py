from __future__ import annotations
import numpy as np
from sklearn.cluster import DBSCAN
from src.util.strategy_manager import Strategy, StrategyParam, StrategyDescription, StrategiesManager
from src.algorithms._features import strategy_features


@StrategiesManager.register('dbscan_sk')
class SklearnDbscanStrategy(Strategy):

    params = {
        'eps': StrategyParam('Максимальное расстояние между объектами', float, 0.5, description='Максимальное расстояние между двумя объектами выборки, при котором один из них считается соседом другого.', min=0, step=0.01, max=100.0),
        'min_samples': StrategyParam('Минимальное количество объектов', int, 5, description='Минимальное количество объектов в окрестности для того, чтобы точка считалась ядром.', min=0, step=1, max=1000),
        'metric': StrategyParam('Метрика', str, 'euclidean', description='Метрика для расчета расстояния между объектами. Выбор: euclidean, manhattan, chebyshev, etc.', choices=['euclidean', 'manhattan', 'chebyshev']),
        'algorithm': StrategyParam('Алгоритм', str, 'auto', description='Алгоритм вычисления расстояний: auto, ball_tree, kd_tree, brute.', choices=['auto', 'ball_tree', 'kd_tree', 'brute']),
        'leaf_size': StrategyParam('Размер листа', int, 30, description='Параметр, влияющий на скорость построения и запросов к дереву.', min=0, step=1, max=1000),
        'p': StrategyParam('Степень Minkowski', float, 2.0, description='Степень для метрики Minkowski.', step=0.01, max=100.0),
        'n_jobs': StrategyParam('Количество потоков', int, 1, description='Число потоков для выполнения задачи (-1 для использования всех доступных).', min=-1, step=1, max=256),
    }

    description = StrategyDescription(
        name='DBSCAN (SKLearn)', text_description='',
        features=strategy_features('dbscan_sk'),
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        model = DBSCAN(eps=params["eps"], min_samples=params["min_samples"], metric=params["metric"], algorithm=params["algorithm"],
        leaf_size=params["leaf_size"], p=params["p"], n_jobs=params["n_jobs"])
        return model.fit_predict(pixels)

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        model = DBSCAN(eps=params["eps"], min_samples=params["min_samples"], metric=params["metric"], algorithm=params["algorithm"],
        leaf_size=params["leaf_size"], p=params["p"], n_jobs=params["n_jobs"])
        return model.fit_predict(points)

