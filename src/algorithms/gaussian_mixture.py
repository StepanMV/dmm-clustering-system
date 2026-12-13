from __future__ import annotations
import numpy as np
from sklearn.mixture import GaussianMixture
from src.core.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures


@AlgorithmStrategiesManager.register('gaussian_mixture_sk')
class SklearnGaussianMixtureStrategy(AlgorithmStrategy):

    params = {
        'n_components': AlgorithmStrategyParam('Количество компонент (k)', int, 3, description='Количество компонент (кластеров).', min=0, step=1, max=100),
        'covariance_type': AlgorithmStrategyParam('Тип ковариации', str, 'full', description='Тип ковариации: full, tied, diag, spherical.', choices=['full', 'tied', 'diag', 'spherical']),
        'tol': AlgorithmStrategyParam('Допустимая ошибка сходимости', float, 0.001, description='Минимальная ошибка сходимости для остановки EM алгоритма.', min=0, step=0.0001, max=100.0),
        'reg_covar': AlgorithmStrategyParam('Регуляризация ковариации', float, 1e-06, description='Добавочная ковариация для обеспечения численной стабильности.', min=0, step=0.000001, max=100.0),
        'max_iter': AlgorithmStrategyParam('Максимальное количество итераций (t)', int, 100, description='Максимальное количество итераций EM алгоритма.', min=0, step=1, max=100),
        'n_init': AlgorithmStrategyParam('Количество инициализаций', int, 1, description='Число начальных запусков алгоритма.', min=0, step=1, max=100),
        'init_params': AlgorithmStrategyParam('Метод инициализации', str, 'kmeans', description='Метод инициализации: kmeans, k-means++, random, random_from_data.', choices=['kmeans', 'k-means++', 'random', 'random_from_data']),
        'random_state': AlgorithmStrategyParam('Состояние случайности', int, 0, description='Инициализация генератора случайных чисел.', min=0, step=1, max=4294967295),
        'warm_start': AlgorithmStrategyParam('Теплый старт', bool, False, description='Рестарт алгоритма с текущих параметров модели.'),
        'verbose': AlgorithmStrategyParam('Уровень логирования', int, 0, description='Уровень логирования.', min=0, step=1, max=100),
        'verbose_interval': AlgorithmStrategyParam('Интервал логирования', int, 10, description='Частота логирования.', min=0, step=1, max=100),
    }

    description = AlgorithmStrategyDescription(
        name='Gaussian Mixture (SKLearn)', text_description='Вероятностная кластеризация смесью гауссовских распределений.',
        features=AlgorithmStrategyFeatures(
            category='Model',
            publication_year=2000,
            large_dataset=False,
            high_dimensional=False,
            stream_data=False,
            spatial_data=False,
            handling_noise=True,
            arbitrary_shape=True,
            sequence_independent=False,
            scalability='Low',
            parameters=0,
            time_complexity='O(k t n²)',
            time_complexity_class='High',
            data_type='Numerical',
        ),
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        model = GaussianMixture(n_components=params["n_components"], covariance_type=params["covariance_type"], 
                                tol=params["tol"], reg_covar=params["reg_covar"], max_iter=params["max_iter"], 
                                n_init=params["n_init"], init_params=params["init_params"], random_state=params["random_state"],
                                warm_start=params["warm_start"], verbose=params["verbose"], verbose_interval=params["verbose_interval"])
        model.fit(pixels)
        return model.predict(pixels)

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        model = GaussianMixture(n_components=params["n_components"], covariance_type=params["covariance_type"],
                                tol=params["tol"], reg_covar=params["reg_covar"], max_iter=params["max_iter"],
                                n_init=params["n_init"], init_params=params["init_params"], random_state=params["random_state"],
                                warm_start=params["warm_start"], verbose=params["verbose"], verbose_interval=params["verbose_interval"])
        model.fit(points)
        return model.predict(points)

