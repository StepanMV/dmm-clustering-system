from __future__ import annotations
import numpy as np
from sklearn.mixture import GaussianMixture
from src.util.strategy_manager import Strategy, StrategyParam, StrategyDescription, StrategiesManager
from src.algorithms._features import strategy_features


@StrategiesManager.register('gaussian_mixture_sk')
class SklearnGaussianMixtureStrategy(Strategy):

    params = {
        'n_components': StrategyParam('Количество компонент', int, 3, description='Количество компонент (кластеров).', min=0, step=1, max=1000),
        'covariance_type': StrategyParam('Тип ковариации', str, 'full', description='Тип ковариации: full, tied, diag, spherical.', choices=['full', 'tied', 'diag', 'spherical']),
        'tol': StrategyParam('Допустимая ошибка сходимости', float, 0.001, description='Минимальная ошибка сходимости для остановки EM алгоритма.', min=0, step=0.0001, max=100.0),
        'reg_covar': StrategyParam('Регуляризация ковариации', float, 1e-06, description='Добавочная ковариация для обеспечения численной стабильности.', min=0, step=0.000001, max=100.0),
        'max_iter': StrategyParam('Максимальное количество итераций', int, 100, description='Максимальное количество итераций EM алгоритма.', min=0, step=1, max=1000),
        'n_init': StrategyParam('Количество инициализаций', int, 1, description='Число начальных запусков алгоритма.', min=0, step=1, max=1000),
        'init_params': StrategyParam('Метод инициализации', str, 'kmeans', description='Метод инициализации: kmeans, k-means++, random, random_from_data.', choices=['kmeans', 'k-means++', 'random', 'random_from_data']),
        'random_state': StrategyParam('Состояние случайности', int, 0, description='Инициализация генератора случайных чисел.', min=0, step=1, max=4294967295),
        'warm_start': StrategyParam('Теплый старт', bool, False, description='Рестарт алгоритма с текущих параметров модели.'),
        'verbose': StrategyParam('Уровень логирования', int, 0, description='Уровень логирования.', min=0, step=1, max=1000),
        'verbose_interval': StrategyParam('Интервал логирования', int, 10, description='Частота логирования.', min=0, step=1, max=1000),
    }

    description = StrategyDescription(
        name='Gaussian Mixture (SKLearn)', text_description='',
        features=strategy_features('gaussian_mixture_sk'),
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

