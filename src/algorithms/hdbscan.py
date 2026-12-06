from __future__ import annotations
import ctypes
import numpy as np
from sklearn.cluster import HDBSCAN
from src.util.strategy_manager import Strategy, StrategyParam, StrategyDescription, StrategiesManager
from src.algorithms._features import strategy_features


@StrategiesManager.register('hdbscan_sk')
class SklearnHdbscanStrategy(Strategy):

    params = {
        'min_cluster_size': StrategyParam('Минимальный размер кластера', int, 5, description='Минимальное количество объектов в кластере.', min=0, step=1, max=1000),
        'min_samples': StrategyParam('Минимальное количество объектов', int, 5, description='Минимальное количество объектов в области плотности.', min=0, step=1, max=1000),
        'cluster_selection_epsilon': StrategyParam('Порог выбора кластера', float, 0.0, description='Дополнительный порог для выбора кластеров.', min=0, step=0.0001, max=100.0),
        'max_cluster_size': StrategyParam('Максимальный размер кластера', int, 2 ** ctypes.sizeof(ctypes.c_int) - 1, description='Максимальный размер кластера.', min=0, step=1),
        'metric': StrategyParam('Метрика', str, 'euclidean', description='Метрика для расчета расстояний: euclidean, manhattan и другие.', choices=['euclidean', 'manhattan', 'chebyshev']),
        'alpha': StrategyParam('Параметр альфа', float, 1.0, description='Управляет уровнем плотности.', min=0, step=0.01, max=100.0),
        'algorithm': StrategyParam('Алгоритм', str, 'auto', description='Алгоритм для построения связей: auto, balltree, kdtree, brute.', choices=['auto', 'balltree', 'kdtree', 'brute']),
        'leaf_size': StrategyParam('Размер листа', int, 40, description='Размер листа для алгоритмов поиска.', min=0, step=1, max=1000),
        'n_jobs': StrategyParam('Количество потоков', int, 1, description='Количество потоков для выполнения задачи (-1 для всех доступных).', min=-1, step=1, max=256),
        'cluster_selection_method': StrategyParam('Метод выбора кластера', str, 'eom', description='Метод: eom или leaf.', choices=['eom', 'leaf']),
        'allow_single_cluster': StrategyParam('Разрешить один кластер', bool, False, description='Разрешить образование одного кластера.'),
        'store_centers': StrategyParam('Сохранение центров', str, 'None', description='Сохранять ли центры кластеров.', choices=['None', 'centroid', 'medoid', 'both']),
        'copy': StrategyParam('Копирование данных', bool, False, description='Делать ли копию входных данных.'),
    }

    description = StrategyDescription(
        name='HDBSCAN (SKLearn)', text_description='',
        features=strategy_features('hdbscan_sk'),
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        model = HDBSCAN(min_cluster_size=params["min_cluster_size"],
                        min_samples=params["min_samples"],
                        cluster_selection_epsilon=params["cluster_selection_epsilon"],
                        max_cluster_size=params["max_cluster_size"],
                        metric=params["metric"],
                        alpha=params["alpha"],
                        algorithm=params["algorithm"],
                        leaf_size=params["leaf_size"],
                        n_jobs=params["n_jobs"],
                        cluster_selection_method=params["cluster_selection_method"],
                        allow_single_cluster=params["allow_single_cluster"],
                        store_centers=None if params["store_centers"] == 'None' else params["store_centers"],
                        copy=params["copy"])
        return model.fit_predict(pixels)

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        model = HDBSCAN(min_cluster_size=params["min_cluster_size"],
                        min_samples=params["min_samples"],
                        cluster_selection_epsilon=params["cluster_selection_epsilon"],
                        max_cluster_size=params["max_cluster_size"],
                        metric=params["metric"],
                        alpha=params["alpha"],
                        algorithm=params["algorithm"],
                        leaf_size=params["leaf_size"],
                        n_jobs=params["n_jobs"],
                        cluster_selection_method=params["cluster_selection_method"],
                        allow_single_cluster=params["allow_single_cluster"],
                        store_centers=None if params["store_centers"] == 'None' else params["store_centers"],
                        copy=params["copy"])
        return model.fit_predict(points)

