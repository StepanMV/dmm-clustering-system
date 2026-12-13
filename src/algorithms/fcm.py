"""
FCM Algorithm Implementation
Автор: Пантелеев Артём [pantelartems@gmail.com]
Последнее обновление: 2026-10-17

Кластеризация методом Fuzzy C-Means на базе pyclustering.cluster.fcm.

Алгоритм вычисляет степени принадлежности точек к кластерам и обновляет
их центры. Для отображения в интерфейсе каждой точке присваивается метка
кластера с наибольшей степенью принадлежности.

Ограничения:
- Начальные центры выбираются через sklearn.cluster.kmeans_plusplus:
  pyclustering.cluster.center_initializer не работает с numpy >= 2
  (обращается к удалённому numpy.warnings).
- C++ часть pyclustering (ccore) собрана не для всех платформ
  (например, отсутствует для macOS arm64). Если её не удаётся
  загрузить, используется реализация на Python.
- Если число кластеров равно числу различных точек, возвращается точное
  разбиение по координатам. Это обходит ошибку нулевых расстояний pyclustering.

Источник:
https://github.com/annoviko/pyclustering/blob/master/pyclustering/cluster/fcm.py
"""

import numpy as np
from pyclustering.cluster.fcm import fcm
from sklearn.cluster import kmeans_plusplus
from sklearn.preprocessing import StandardScaler

from src.util.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures
from src.util.feature_validation import (
    prepare_features, positive_integer, positive_real,
)


@AlgorithmStrategiesManager.register('fcm_pyc')
class PyclusteringFcmStrategy(AlgorithmStrategy):
    """Стратегия кластеризации методом FCM из pyclustering."""

    params = {
        'n_clusters': AlgorithmStrategyParam('Количество кластеров', int, 3, description='От 1 до количества различных объектов в данных.', min=0, step=1, max=100),
        'm': AlgorithmStrategyParam('Фаззи-фактор', float, 2.0, description='Степень нечёткости кластеров; строго больше 1.', min=0, step=0.01, max=100.0),
        'tolerance': AlgorithmStrategyParam('Допуск перемещения центров', float, 0.001, description='Порог максимального квадрата смещения центра; строго больше 0.', min=0, step=0.0001, max=100.0),
        'itermax': AlgorithmStrategyParam('Максимальное число итераций', int, 200, description='Положительное ограничение числа итераций FCM.', min=0, step=1, max=100),
        'init': AlgorithmStrategyParam('Инициализация центров', str, 'kmeans++', description='kmeans++ или случайный выбор различных объектов.', choices=['kmeans++', 'random']),
        'random_state': AlgorithmStrategyParam('Состояние случайности', int, 42, description='Seed начальных центров: целое число от 0 до 4294967295.', min=0, step=1, max=4294967295),
        'normalize': AlgorithmStrategyParam('Нормализовать данные', bool, False, description='StandardScaler: нулевое среднее и единичная дисперсия признаков.'),
        'ccore': AlgorithmStrategyParam('Использовать C++', bool, True, description='Использовать CCORE, если доступно; иначе перейти на Python.'),
    }

    description = AlgorithmStrategyDescription(
        name='FCM (PyClustering)', text_description='Расширенный Fuzzy C-Means: выбор начальных центров и нормализация',
        features=AlgorithmStrategyFeatures(
            category='Model',
            publication_year=1984,
            large_dataset=False,
            high_dimensional=False,
            stream_data=False,
            spatial_data=False,
            handling_noise=False,
            arbitrary_shape=False,
            sequence_independent=False,
            scalability='Intermediate',
            parameters=1,
            time_complexity='O(n)',
            time_complexity_class='Low',
            data_type='Numerical',
        ),
    )

    def _cluster(self, data, params):
        """Запускает FCM и возвращает метки кластеров."""
        features = prepare_features(data)
        for name in ("n_clusters", "itermax"):
            positive_integer(name, params[name])
        positive_integer("random_state", params["random_state"], allow_zero=True)
        if params["random_state"] > 2**32 - 1:
            raise ValueError("random_state должен быть не больше 4294967295.")
        positive_real("m", params["m"])
        if params["m"] <= 1:
            raise ValueError("m должен быть строго больше 1.")
        positive_real("tolerance", params["tolerance"])
        if params["init"] not in ("kmeans++", "random"):
            raise ValueError("init должен быть kmeans++ или random.")

        if params["normalize"]:
            features = StandardScaler().fit_transform(features)
        unique, inverse = np.unique(features, axis=0, return_inverse=True)
        n_clusters = params["n_clusters"]
        if n_clusters > len(unique):
            raise ValueError("n_clusters превышает количество различных объектов.")
        # Точное разбиение с нулевой целевой функцией обходит ошибку
        # обработки нулевых расстояний в pyclustering 0.10.1.2.
        if n_clusters == len(unique):
            return inverse.astype(np.intp, copy=False)

        if params["init"] == "kmeans++":
            centers, _ = kmeans_plusplus(features, n_clusters,
                                         random_state=params["random_state"])
        else:
            rng = np.random.default_rng(params["random_state"])
            centers = unique[rng.choice(len(unique), n_clusters, replace=False)]

        kwargs = {name: params[name] for name in ("m", "tolerance", "itermax")}
        try:
            model = fcm(features, centers, ccore=params["ccore"], **kwargs)
            model.process()
        except OSError:
            if not params["ccore"]:
                raise
            model = fcm(features, centers, ccore=False, **kwargs)
            model.process()

        labels = np.full(len(features), -1, dtype=np.intp)
        for index, cluster in enumerate(model.get_clusters()):
            labels[cluster] = index
        if (np.any(labels < 0) or not np.isfinite(model.get_centers()).all()
                or not np.isfinite(model.get_membership()).all()):
            raise ValueError("FCM не получил конечное разбиение; проверьте масштаб данных и m.")
        return labels

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        """
        Кластеризация точек методом FCM.

        Parameters:
        -----------
        points : ndarray
            Точки данных в виде массива (n_samples, n_features).
        params : dict
            Параметры запуска стратегии.

        Returns:
        --------
        ndarray
            Метка кластера для каждой точки.
        """
        return self._cluster(points, params)

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        """
        Кластеризация изображения методом FCM.

        Parameters:
        -----------
        pixels : ndarray
            Пиксели изображения в виде массива признаков.
        params : dict
            Параметры запуска стратегии.

        Returns:
        --------
        ndarray
            Метка кластера для каждого пикселя.
        """
        return self._cluster(pixels, params)
