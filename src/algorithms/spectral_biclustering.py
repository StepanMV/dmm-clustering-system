from __future__ import annotations
import numpy as np
from sklearn.cluster import SpectralBiclustering
from src.core.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures


@AlgorithmStrategiesManager.register('spectral_biclustering_sk')
class SklearnSpectralBiclusteringStrategy(AlgorithmStrategy):

    params = {
        'n_clusters': AlgorithmStrategyParam('Количество кластеров', int, 3, description='Количество кластеров для выделения.', min=0, step=1, max=100),
        'method': AlgorithmStrategyParam('Метод', str, 'bistochastic', description='Метод выбора: scale, log, logit.', choices=['scale', 'log', 'logit', 'bistochastic']),
        'n_components': AlgorithmStrategyParam('Количество компонент', int, 6, description='Количество компонент для анализа.', min=0, step=1, max=100),
        'n_best': AlgorithmStrategyParam('Количество лучших компонент', int, 3, description='Количество лучших компонент для возврата.', min=0, step=1, max=100),
        'svd_method': AlgorithmStrategyParam('Метод SVD', str, 'randomized', description='Метод SVD: randomized, arpack.', choices=['randomized', 'arpack']),
        'n_svd_vecs': AlgorithmStrategyParam('Количество векторов SVD', int, 0, description='Максимальное число векторов для вычисления SVD.', min=0, step=1, max=100),
        'mini_batch': AlgorithmStrategyParam('Мини-пакетный режим', bool, False, description='Использовать мини-пакетный режим для ускорения вычислений.'),
        'init': AlgorithmStrategyParam('Метод инициализации', str, 'k-means++', description='Метод инициализации: k-means++, random.', choices=['k-means++', 'random']),
        'random_state': AlgorithmStrategyParam('Состояние случайности', int, 0, description='Инициализация генератора случайных чисел.', min=0, step=1, max=4294967295),
    }

    description = AlgorithmStrategyDescription(
        name='Spectral Biclustering (SKLearn)', text_description='Спектральная бикластеризация, одновременно группирующая строки и столбцы матрицы.',
        features=AlgorithmStrategyFeatures(
            category='Model',
            publication_year=2003,
            large_dataset=False,
            high_dimensional=True,
            stream_data=False,
            spatial_data=False,
            handling_noise=False,
            arbitrary_shape=False,
            sequence_independent=False,
            scalability='Low',
            parameters=2,
            time_complexity='O(n d min(n, d))',
            time_complexity_class='High',
            data_type='Numerical',
        ),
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

