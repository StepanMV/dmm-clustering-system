from __future__ import annotations
import numpy as np
from sklearn.cluster import SpectralBiclustering
from src.util.strategy_manager import Strategy, StrategyParam, StrategyDescription, StrategiesManager
from src.algorithms._features import strategy_features


@StrategiesManager.register('spectral_biclustering_sk')
class SklearnSpectralBiclusteringStrategy(Strategy):

    params = {
        'n_clusters': StrategyParam('Количество кластеров', int, 3, description='Количество кластеров для выделения.', min=0, step=1, max=1000),
        'method': StrategyParam('Метод', str, 'bistochastic', description='Метод выбора: scale, log, logit.', choices=['scale', 'log', 'logit', 'bistochastic']),
        'n_components': StrategyParam('Количество компонент', int, 6, description='Количество компонент для анализа.', min=0, step=1, max=1000),
        'n_best': StrategyParam('Количество лучших компонент', int, 3, description='Количество лучших компонент для возврата.', min=0, step=1, max=1000),
        'svd_method': StrategyParam('Метод SVD', str, 'randomized', description='Метод SVD: randomized, arpack.', choices=['randomized', 'arpack']),
        'n_svd_vecs': StrategyParam('Количество векторов SVD', int, 0, description='Максимальное число векторов для вычисления SVD.', min=0, step=1, max=1000),
        'mini_batch': StrategyParam('Мини-пакетный режим', bool, False, description='Использовать мини-пакетный режим для ускорения вычислений.'),
        'init': StrategyParam('Метод инициализации', str, 'k-means++', description='Метод инициализации: k-means++, random.', choices=['k-means++', 'random']),
        'random_state': StrategyParam('Состояние случайности', int, 0, description='Инициализация генератора случайных чисел.', min=0, step=1, max=4294967295),
    }

    description = StrategyDescription(
        name='Spectral Biclustering (SKLearn)', text_description='',
        features=strategy_features('spectral_biclustering_sk'),
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        model = SpectralBiclustering(n_clusters=params["n_clusters"], method=params["method"], n_components=params["n_components"], 
                                     n_best=params["n_best"], svd_method=params["svd_method"], n_svd_vecs=params["n_svd_vecs"], 
                                     mini_batch=params["mini_batch"], init=params["init"], random_state=params["random_state"])
        model.fit(pixels)
        return model.row_labels_

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        model = SpectralBiclustering(n_clusters=params["n_clusters"], method=params["method"], n_components=params["n_components"], 
                                     n_best=params["n_best"], svd_method=params["svd_method"], n_svd_vecs=params["n_svd_vecs"], 
                                     mini_batch=params["mini_batch"], init=params["init"], random_state=params["random_state"])
        model.fit(points)
        return model.row_labels_

