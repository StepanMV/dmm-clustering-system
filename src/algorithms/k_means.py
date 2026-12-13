"""
KMeans Algorithm Implementation
Автор: Мысин Юрий [yuriymysin@yandex.ru]
Последнее обновление: 2025-12-11
"""

import numpy as np

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.util.algorithm_strategy_manager import (
    AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager,
    AlgorithmStrategyFeatures,
)


@AlgorithmStrategiesManager.register("kmeans_sk")
class KMeansStrategy(AlgorithmStrategy):
    """
    Использует KMeans из sklearn
    """

    params = {
        'n_clusters': AlgorithmStrategyParam('Количество кластеров (k)', int, 3, description='Желаемое количество кластеров для KMeans. Примеры: 2, 3, 4, 5...' , min=0, max=100, step=1),
        'init': AlgorithmStrategyParam('Метод инициализации', str, 'k-means++', description='Метод инициализации центроидов: - k-means++: умная инициализация (рекомендуется) - random: случайная инициализация' , choices=['k-means++', 'random']),
        'n_init': AlgorithmStrategyParam('Количество инициализаций', int, 10, description='Количество различных инициализаций для выбора лучшего результата. Больше значений = лучше результат, но медленнее. Рекомендуется: 10-20.' , min=0, max=100, step=1),
        'max_iter': AlgorithmStrategyParam('Максимум итераций (t)', int, 300, description='Максимальное количество итераций алгоритма KMeans. Рекомендуется: 300-500.' , min=0, max=100, step=1),
        'random_state': AlgorithmStrategyParam('Состояние случайности', int, 42, description='Инициализация генератора случайных чисел для воспроизводимости результатов.' , min=0, max=4294967295, step=1),
        'use_pca': AlgorithmStrategyParam('Использовать PCA', bool, True, description='Включить/выключить PCA декомпозицию перед кластеризацией. Если False, используется только стандартизация данных.'),
        'n_components': AlgorithmStrategyParam('Количество компонент PCA (d)', int, 0, description='Количество главных компонент для PCA декомпозиции. Если 0, используется автоматический выбор (min(n_samples, n_features)). Рекомендуется: 2-3 для визуализации, больше для сохранения информации.' , min=0, max=100, step=1),
    }

    description = AlgorithmStrategyDescription(
        name="K-Means (scikit-learn)",
        text_description="Кластеризация KMeans из sklearn",
        features=AlgorithmStrategyFeatures(
            category='Partitioning',
            publication_year=1967,
            large_dataset=False,
            high_dimensional=False,
            stream_data=False,
            spatial_data=False,
            handling_noise=False,
            arbitrary_shape=False,
            sequence_independent=False,
            scalability='High',
            parameters=2,
            time_complexity='O(n k d t)',
            time_complexity_class='Intermediate',
            data_type='Numerical',
        )
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        """
        Кластеризация изображения методом KMeans.
        """
        pixels = np.asarray(pixels, dtype=np.float64)

        # Коррекция формата данных
        if pixels.shape[0] < pixels.shape[1] and pixels.shape[0] <= 10:
            pixels = pixels.T

        # Ограничение размера данных для предотвращения зависания
        MAX_SAMPLES = 10000  # Максимальное количество пикселей для обработки

        if len(pixels) > MAX_SAMPLES:
            # Равномерная выборка по сетке для лучшего покрытия изображения
            step = int(np.sqrt(len(pixels) / MAX_SAMPLES))
            indices = np.arange(0, len(pixels), step)[:MAX_SAMPLES]
            sample_pixels = pixels[indices]
            use_sampling = True
        else:
            sample_pixels = pixels
            use_sampling = False

        # Стандартизация данных
        scaler = StandardScaler()
        pixel_values_scaled = scaler.fit_transform(sample_pixels)

        # PCA декомпозиция (если включена)
        pca = None
        if params["use_pca"]:
            n_components = params["n_components"]
            if n_components == 0 or n_components is None:
                # Автоматический выбор: минимум между количеством образцов и признаков
                n_components = min(sample_pixels.shape[0], sample_pixels.shape[1])
                # Ограничиваем максимальное количество компонент для производительности
                n_components = min(n_components, 50)

            pca = PCA(n_components=n_components)
            pixel_values_scaled = pca.fit_transform(pixel_values_scaled)

        # KMeans кластеризация
        model = KMeans(
            n_clusters=int(params["n_clusters"]),
            init=params["init"],
            n_init=int(params["n_init"]),
            max_iter=int(params["max_iter"]),
            random_state=int(params["random_state"]) if params["random_state"] is not None else None
        )
        sample_labels = model.fit_predict(pixel_values_scaled)

        if use_sampling:
            # Применяем те же преобразования к полному набору данных
            pixels_scaled = scaler.transform(pixels)
            if params["use_pca"] and pca is not None:
                pixels_scaled = pca.transform(pixels_scaled)
            labels = model.predict(pixels_scaled)
        else:
            labels = sample_labels

        return labels

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        """
        Кластеризация точек методом KMeans.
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

        # KMeans кластеризация
        model = KMeans(
            n_clusters=int(params["n_clusters"]),
            init=params["init"],
            n_init=int(params["n_init"]),
            max_iter=int(params["max_iter"]),
            random_state=int(params["random_state"]) if params["random_state"] is not None else None
        )
        labels = model.fit_predict(points_scaled)

        return labels
