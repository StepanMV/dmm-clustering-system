from __future__ import annotations
import ctypes
import numpy as np
from sklearn.cluster import HDBSCAN
from src.util.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures


@AlgorithmStrategiesManager.register('hdbscan_sk')
class SklearnHdbscanStrategy(AlgorithmStrategy):

    params = {
        'min_cluster_size': AlgorithmStrategyParam('Минимальный размер кластера', int, 5, description='Минимальное количество объектов в кластере.', min=0, step=1, max=100),
        'min_samples': AlgorithmStrategyParam('Минимальное количество объектов', int, 5, description='Минимальное количество объектов в области плотности.', min=0, step=1, max=100),
        'cluster_selection_epsilon': AlgorithmStrategyParam('Порог выбора кластера', float, 0.0, description='Дополнительный порог для выбора кластеров.', min=0, step=0.0001, max=100.0),
        'max_cluster_size': AlgorithmStrategyParam('Максимальный размер кластера', int, 2 ** ctypes.sizeof(ctypes.c_int) - 1, description='Максимальный размер кластера.', min=0, step=1),
        'metric': AlgorithmStrategyParam('Метрика', str, 'euclidean', description='Метрика для расчета расстояний: euclidean, manhattan и другие.', choices=['euclidean', 'manhattan', 'chebyshev']),
        'alpha': AlgorithmStrategyParam('Параметр альфа', float, 1.0, description='Управляет уровнем плотности.', min=0, step=0.01, max=100.0),
        'algorithm': AlgorithmStrategyParam('Алгоритм', str, 'auto', description='Алгоритм для построения связей: auto, balltree, kdtree, brute.', choices=['auto', 'balltree', 'kdtree', 'brute']),
        'leaf_size': AlgorithmStrategyParam('Размер листа', int, 40, description='Размер листа для алгоритмов поиска.', min=0, step=1, max=100),
        'n_jobs': AlgorithmStrategyParam('Количество потоков', int, 1, description='Количество потоков для выполнения задачи (-1 для всех доступных).', min=-1, step=1, max=256),
        'cluster_selection_method': AlgorithmStrategyParam('Метод выбора кластера', str, 'eom', description='Метод: eom или leaf.', choices=['eom', 'leaf']),
        'allow_single_cluster': AlgorithmStrategyParam('Разрешить один кластер', bool, False, description='Разрешить образование одного кластера.'),
        'store_centers': AlgorithmStrategyParam('Сохранение центров', str, 'None', description='Сохранять ли центры кластеров.', choices=['None', 'centroid', 'medoid', 'both']),
        'copy': AlgorithmStrategyParam('Копирование данных', bool, False, description='Делать ли копию входных данных.'),
    }

    description = AlgorithmStrategyDescription(
        name='HDBSCAN (SKLearn)', text_description='Иерархическая плотностная кластеризация со стабильными кластерами и выделением шума.',
        features=AlgorithmStrategyFeatures(
            category='Density',
            publication_year=2013,
            large_dataset=True,
            high_dimensional=False,
            stream_data=False,
            spatial_data=True,
            handling_noise=True,
            arbitrary_shape=True,
            sequence_independent=True,
            scalability='Intermediate',
            parameters=3,
            time_complexity='O(n log n)',
            time_complexity_class='Intermediate',
            data_type='Numerical',
        ),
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

