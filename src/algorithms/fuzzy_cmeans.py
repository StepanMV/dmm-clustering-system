from __future__ import annotations
import numpy as np
from skfuzzy.cluster import cmeans
from src.core.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures


@AlgorithmStrategiesManager.register('fuzzy_cmeans')
class SkfuzzyFcmStrategy(AlgorithmStrategy):
    """Метод кластеризации с использованием Fuzzy C-Means из библиотеки scikit-fuzzy"""

    params = {
        'n_clusters': AlgorithmStrategyParam('Количество кластеров', int, 3, description='(Number of clusters) Количество кластеров для разбиения', min=0, step=1, max=100),
        'm': AlgorithmStrategyParam('Фаззи-фактор', float, 2.0, description='(Fuzziness factor) Определяет степень размытости кластеров. Фактор должен быть строго больше 1 (m > 1)', step=0.01, max=100.0),
        'error': AlgorithmStrategyParam('Допустимая ошибка', float, 0.005, description='(Tolerance) Критерий остановки алгоритма', min=0, step=0.0001, max=100.0),
        'maxiter': AlgorithmStrategyParam('Максимальное число итераций', int, 1000, description='(Max iterations) Максимальное количество итераций', min=0, step=1, max=1000),
    }

    description = AlgorithmStrategyDescription(
        name='Fuzzy C-Means', text_description='Нечёткая кластеризация, в которой каждая точка принадлежит кластерам с различной степенью.',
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

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        pixels_t = np.transpose(pixels)
        cntr, u, _, _, _, _, _ = cmeans(pixels_t, 
                                        c=int(params["n_clusters"]), 
                                        m=float(params["m"]), 
                                        error=float(params["error"]), 
                                        maxiter=int(params["maxiter"]), 
                                        init=None)
        cluster_membership = np.argmax(u, axis=0)
        return cluster_membership

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        points_t = np.transpose(points)
        cntr, u, _, _, _, _, _ = cmeans(points_t, 
                                        c=int(params["n_clusters"]), 
                                        m=float(params["m"]), 
                                        error=float(params["error"]), 
                                        maxiter=int(params["maxiter"]), 
                                        init=None)
        cluster_membership = np.argmax(u, axis=0)
        return cluster_membership

