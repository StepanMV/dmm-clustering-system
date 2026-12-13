from __future__ import annotations
import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler
from src.core.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures


@AlgorithmStrategiesManager.register('spectral_clustering_sk')
class SklearnSpectralClusteringStrategy(AlgorithmStrategy):

    params = {
        'n_clusters': AlgorithmStrategyParam('Количество кластеров', int, 3, description='Количество кластеров для выделения.', min=0, step=1, max=100),
        'affinity': AlgorithmStrategyParam('Функция сходства', str, 'rbf', description='Функция сходства: rbf, nearest_neighbors, precomputed, precomputed_nearest_neighbors.', choices=['rbf', 'nearest_neighbors', 'precomputed', 'precomputed_nearest_neighbors']),
        'gamma': AlgorithmStrategyParam('Параметр ядра RBF', int, 1.0, description="Параметр gamma для ядра RBF. Используется, если affinity='rbf'.", min=0, step=1, max=100),
        'n_neighbors': AlgorithmStrategyParam('Количество соседей', int, 10, description="Количество соседей для affinity='nearest_neighbors'.", min=0, step=1, max=100),
        'eigen_solver': AlgorithmStrategyParam('Решатель собственных значений', str, 'arpack', description='Решатель собственных значений: arpack, lobpcg, amg.', choices=['arpack', 'lobpcg', 'amg', None]),
        'random_state': AlgorithmStrategyParam('Состояние случайности', int, 0, description='Инициализация генератора случайных чисел.', min=0, step=1, max=4294967295),
    }

    description = AlgorithmStrategyDescription(
        name='Spectral Clustering (SKLearn)', text_description='Спектральная кластеризация по собственным векторам матрицы сходства.',
        features=AlgorithmStrategyFeatures(
            category='Hierarchical',
            publication_year=2002,
            large_dataset=False,
            high_dimensional=False,
            stream_data=False,
            spatial_data=False,
            handling_noise=False,
            arbitrary_shape=False,
            sequence_independent=True,
            scalability='Low',
            parameters=1,
            time_complexity='O(n)',
            time_complexity_class='Low',
            data_type='Numerical',
        ),
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        """
        Кластеризация изображения методом Spectral Clustering.
        ОПТИМИЗИРОВАНО: Добавлена выборка для больших изображений.
        """
        pixels = np.asarray(pixels, dtype=np.float64)
        
        # Коррекция формата данных
        if pixels.shape[0] < pixels.shape[1] and pixels.shape[0] <= 10:
            pixels = pixels.T
        
        # Ограничение размера данных для предотвращения зависания
        MAX_SAMPLES = 10000  # Максимальное количество пикселей для обработки
        original_shape = pixels.shape
        
        if len(pixels) > MAX_SAMPLES:
            # ОПТИМИЗАЦИЯ: Используем стратегическую выборку вместо случайной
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

        model = SpectralClustering(n_clusters=params["n_clusters"],
                                     affinity=params["affinity"],
                                     gamma=params["gamma"],
                                     n_neighbors=params["n_neighbors"],
                                     eigen_solver=params["eigen_solver"],
                                     random_state=params["random_state"])
        sample_labels = model.fit_predict(pixel_values_scaled)
        
        if use_sampling:
            # ОПТИМИЗАЦИЯ: Используем более быстрый алгоритм для больших данных
            from sklearn.neighbors import KNeighborsClassifier
            # Уменьшаем количество соседей для ускорения
            n_neighbors = min(3, len(sample_pixels) // 10)
            knn = KNeighborsClassifier(n_neighbors=max(1, n_neighbors), 
                                       algorithm='ball_tree' if len(pixels) > 10000 else 'auto',
                                       n_jobs=-1)  # Используем все ядра
            knn.fit(sample_pixels, sample_labels)
            labels = knn.predict(pixels)
        else:
            labels = sample_labels
            
        return labels


    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        model = SpectralClustering(n_clusters=params["n_clusters"],
                                     affinity=params["affinity"],
                                     gamma=params["gamma"],
                                     n_neighbors=params["n_neighbors"],
                                     eigen_solver=params["eigen_solver"],
                                     random_state=params["random_state"])
        labels = model.fit_predict(points)
        return labels

