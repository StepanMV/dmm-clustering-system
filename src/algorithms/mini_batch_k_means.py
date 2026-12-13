"""
MiniBatchKMeans Clustering Algorithm Implementation
Автор: Левинский Григорий [glevinskiy@gmail.com]
Последнее обновление: 2025-12-16
"""

import numpy as np
from typing import Dict, List

from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.util.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures


@AlgorithmStrategiesManager.register('minibatchkmeans_sk')
class MiniBatchKMeansStrategy(AlgorithmStrategy):
    """
    Использует MiniBatchKMeans из sklearn
    
    MiniBatchKMeans - это быстрая версия KMeans, которая использует
    мини-батчи для обработки данных. Подходит для больших наборов данных.
    """

    params = {
        'n_clusters': AlgorithmStrategyParam('Количество кластеров (k)', int, 3, description='Желаемое количество кластеров для MiniBatchKMeans. Примеры: 2, 3, 4, 5...', min=0, step=1, max=100),
        'init': AlgorithmStrategyParam('Метод инициализации', str, 'k-means++', description='Метод инициализации центроидов: - k-means++: умная инициализация (рекомендуется) - random: случайная инициализация', choices=['k-means++', 'random']),
        'max_iter': AlgorithmStrategyParam('Максимум итераций (t)', int, 100, description='Максимальное количество итераций алгоритма MiniBatchKMeans. Рекомендуется: 100-300.', min=0, step=1, max=100),
        'batch_size': AlgorithmStrategyParam('Размер батча (b)', int, 100, description='Размер мини-батча для обработки данных. Большие значения дают более точные результаты, но медленнее. Рекомендуется: 100-1000.', min=0, step=1, max=100),
        'verbose': AlgorithmStrategyParam('Подробный вывод', bool, False, description='Включить/выключить подробный вывод процесса кластеризации.'),
        'compute_labels': AlgorithmStrategyParam('Вычислять метки', bool, True, description='Вычислять метки для всех точек после обучения. Если False, метки будут вычисляться только при необходимости.'),
        'random_state': AlgorithmStrategyParam('Состояние случайности', int, 42, description='Инициализация генератора случайных чисел для воспроизводимости результатов.', min=0, step=1, max=4294967295),
        'reassignment_ratio': AlgorithmStrategyParam('Коэффициент перераспределения', float, 0.01, description='Коэффициент перераспределения центроидов. Контролирует частоту перераспределения центров кластеров. Рекомендуется: 0.01-0.1.', min=0, step=0.01, max=1),
        'use_pca': AlgorithmStrategyParam('Использовать PCA', bool, True, description='Включить/выключить PCA декомпозицию перед кластеризацией. Если False, используется только стандартизация данных.'),
        'n_components': AlgorithmStrategyParam('Количество компонент PCA (d)', int, 0, description='Количество главных компонент для PCA декомпозиции. Если 0, используется автоматический выбор (min(n_samples, n_features)). Рекомендуется: 2-3 для визуализации, больше для сохранения информации.', min=0, step=1, max=100),
    }

    description = AlgorithmStrategyDescription(
        name='MiniBatchKMeans (SKLearn)', text_description='Кластеризация MiniBatchKMeans из sklearn',
        features=AlgorithmStrategyFeatures(
            category='Partitioning',
            publication_year=2010,
            large_dataset=True,
            high_dimensional=False,
            stream_data=True,
            spatial_data=False,
            handling_noise=False,
            arbitrary_shape=False,
            sequence_independent=False,
            scalability='High',
            parameters=2,
            time_complexity='O(t b k d)',
            time_complexity_class='Intermediate',
            data_type='Numerical',
        ),
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        """
        Кластеризация изображения методом MiniBatchKMeans.
        """
        pixels = np.asarray(pixels, dtype=np.float64)

        # Коррекция формата данных
        if pixels.shape[0] < pixels.shape[1] and pixels.shape[0] <= 10:
            pixels = pixels.T

        # Стандартизация данных
        scaler = StandardScaler()
        pixel_values_scaled = scaler.fit_transform(pixels)

        # PCA декомпозиция (если включена)
        pca = None
        if params["use_pca"]:
            n_components = params["n_components"]
            if n_components == 0 or n_components is None:
                # Автоматический выбор: минимум между количеством образцов и признаков
                n_components = min(pixels.shape[0], pixels.shape[1])
                # Ограничиваем максимальное количество компонент для производительности
                n_components = min(n_components, 50)

            pca = PCA(n_components=n_components)
            pixel_values_scaled = pca.fit_transform(pixel_values_scaled)

        # MiniBatchKMeans кластеризация
        model = MiniBatchKMeans(
            n_clusters=int(params["n_clusters"]),
            init=params["init"],
            max_iter=int(params["max_iter"]),
            batch_size=int(params["batch_size"]),
            verbose=bool(params["verbose"]),
            compute_labels=bool(params["compute_labels"]),
            random_state=int(params["random_state"]) if params["random_state"] is not None else None,
            reassignment_ratio=float(params["reassignment_ratio"])
        )
        labels = model.fit_predict(pixel_values_scaled)

        return labels

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        """
        Кластеризация точек методом MiniBatchKMeans.
        """
        points = np.asarray(points, dtype=np.float64)

        # Коррекция формата данных
        if points.shape[0] < points.shape[1] and points.shape[0] <= 10:
            points = points.T

        # Стандартизация данных
        scaler = StandardScaler()
        points_scaled = scaler.fit_transform(points)

        # PCA декомпозиция (если включена)
        if params["use_pca"]:
            n_components = params["n_components"]
            if n_components == 0 or n_components is None:
                # Автоматический выбор: минимум между количеством образцов и признаков
                n_components = min(points.shape[0], points.shape[1])
                # Ограничиваем максимальное количество компонент для производительности
                n_components = min(n_components, 50)

            pca = PCA(n_components=n_components)
            points_scaled = pca.fit_transform(points_scaled)

        # MiniBatchKMeans кластеризация
        model = MiniBatchKMeans(
            n_clusters=int(params["n_clusters"]),
            init=params["init"],
            max_iter=int(params["max_iter"]),
            batch_size=int(params["batch_size"]),
            verbose=bool(params["verbose"]),
            compute_labels=bool(params["compute_labels"]),
            random_state=int(params["random_state"]) if params["random_state"] is not None else None,
            reassignment_ratio=float(params["reassignment_ratio"])
        )
        labels = model.fit_predict(points_scaled)

        return labels

