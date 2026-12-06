from __future__ import annotations
import numpy as np
from sklearn.cluster import OPTICS
from src.util.strategy_manager import Strategy, StrategyParam, StrategyDescription, StrategiesManager
from src.algorithms._features import strategy_features


@StrategiesManager.register('optics_sk')
class SklearnOpticsStrategy(Strategy):

    params = {
        'min_samples': StrategyParam('Минимальное количество объектов', int, 5, description='Минимальное количество объектов в окрестности для формирования кластера.', min=0, step=1, max=1000),
        'max_eps': StrategyParam('Максимальное расстояние', float, float('inf'), description='Максимальное расстояние между двумя объектами для включения в один кластер.', min=0, step=0.01),
        'metric': StrategyParam('Метрика', str, 'minkowski', description='Метрика для расчета расстояния между объектами.', choices=['euclidean', 'manhattan', 'minkowski']),
        'p': StrategyParam('Степень Minkowski', float, 2.0, description='Степень для метрики Minkowski.', step=0.01, max=100.0),
        'cluster_method': StrategyParam('Метод кластеризации', str, 'xi', description='Метод: dbscan или xi.', choices=['xi', 'dbscan']),
        'eps': StrategyParam('Пороговое значение для кластеризации', float, float('inf'), description='Максимальное расстояние между соседями для образования кластера.', min=0, step=0.01),
        'xi': StrategyParam('Порог для метода xi', float, 0.05, description='Уровень значимости для метода xi.', min=0, step=0.01, max=1.0),
        'predecessor_correction': StrategyParam('Коррекция предшественников', bool, True, description='Корректировать предшественников для метода xi.'),
        'min_cluster_size': StrategyParam('Минимальный размер кластера', float, 5, description='Минимальное число объектов в кластере.', min=0, step=0.01, max=100.0),
        'algorithm': StrategyParam('Алгоритм', str, 'auto', description='Алгоритм вычисления расстояний: auto, ball_tree, kd_tree, brute.', choices=['auto', 'ball_tree', 'kd_tree', 'brute']),
        'leaf_size': StrategyParam('Размер листа', int, 30, description='Размер листа, влияющий на производительность.', min=0, step=1, max=1000),
        'n_jobs': StrategyParam('Количество потоков', int, 1, description='Число потоков для выполнения задачи (-1 для использования всех доступных).', min=-1, step=1, max=256),
    }

    description = StrategyDescription(
        name='OPTICS (SKLearn)', text_description='',
        features=strategy_features('optics_sk'),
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

