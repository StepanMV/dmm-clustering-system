"""
DENCLUE Algorithm Implementation
Автор: Пантелеев Артём [pantelartems@gmail.com]
Последнее обновление: 2026-10-17

Кластеризация методом DENCLUE на базе NumPy и SciPy.

Алгоритм оценивает плотность гауссовскими ядрами, перемещает точки
к аттракторам плотности и объединяет связанные аттракторы в кластеры.
Точки с низкой плотностью и малые кластеры помечаются как шум (-1).

Ограничения:
- Плотность считается как среднее гауссовских влияний без нормировки KDE.
  Порог xi задаётся в диапазоне от 0 до 1.
- Связность аттракторов проверяется вдоль отрезков с шагом не больше sigma/2.
  Это численное приближение условия плотностной связности.
- Сложность поиска аттракторов квадратична по числу различных точек.
  Для изображений рекомендуется предварительно уменьшить разрешение.

Источник:
https://s.aaai.org/Papers/KDD/1998/KDD98-009.pdf
"""

import warnings

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

from src.util.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures
from src.util.feature_validation import (
    prepare_features, positive_integer, positive_real,
)


class DENCLUE:
    """Плотностная кластеризация: fit_predict(X), labels_, attractors_, density_.

    xi задаётся в единицах mean(exp(-distance² / (2*sigma²))), от 0 до 1.
    Повторяющиеся точки учитываются с весами; матрица расстояний строится
    блоками. Стоимость поиска аттракторов O(max_iter * u² * d), где u —
    число различных точек. Для больших изображений следует уменьшить размер.
    """

    def __init__(self, sigma=0.5, xi=0.01, tolerance=0.0001, max_iter=200,
                 merge_radius=0.5, min_cluster_size=1, normalize=False,
                 batch_size=128):
        """Инициализирует параметры алгоритма DENCLUE."""
        self.sigma = sigma
        self.xi = xi
        self.tolerance = tolerance
        self.max_iter = max_iter
        self.merge_radius = merge_radius
        self.min_cluster_size = min_cluster_size
        self.normalize = normalize
        self.batch_size = batch_size

    def _validate(self):
        """Проверяет допустимые значения параметров алгоритма."""
        for name in ("sigma", "tolerance", "merge_radius"):
            positive_real(name, getattr(self, name))
        positive_real("xi", self.xi, allow_zero=True)
        if self.xi > 1:
            raise ValueError("xi должен принадлежать [0, 1].")
        for name in ("max_iter", "min_cluster_size", "batch_size"):
            positive_integer(name, getattr(self, name))

    def _weights(self, queries):
        """Вычисляет гауссовские влияния с учётом повторяющихся точек."""
        distances = cdist(queries, self._samples)
        with np.errstate(over="ignore", under="ignore"):
            weights = np.exp(-0.5 * np.square(distances / self.sigma))
        return weights * self._counts

    def _density(self, queries):
        """Вычисляет плотность точек блоками размера batch_size."""
        result = np.empty(len(queries))
        for start in range(0, len(queries), self.batch_size):
            block = queries[start:start + self.batch_size]
            result[start:start + len(block)] = self._weights(block).sum(axis=1) / self._counts.sum()
        return result

    def _connected(self, left, right):
        """Проверяет плотность между аттракторами с шагом не больше sigma/2.

        Это дискретная аппроксимация непрерывного условия DENCLUE.
        Концы отрезка уже проверены на плотность >= xi.
        """
        distance = np.linalg.norm(right - left)
        steps = max(2, int(np.ceil(2 * distance / self.sigma)))
        for start in range(1, steps, self.batch_size):
            fractions = np.arange(start, min(start + self.batch_size, steps)) / steps
            queries = left + fractions[:, None] * (right - left)
            if np.any(self._density(queries) < self.xi):
                return False
        return True

    def fit(self, data):
        """
        Выполняет кластеризацию данных методом DENCLUE.

        Parameters:
        -----------
        data : array-like
            Массив точек в формате (n_samples, n_features).

        Returns:
        --------
        DENCLUE
            Обученная модель с метками labels_ и аттракторами attractors_.
        """
        self._validate()
        features = prepare_features(data)
        self.scaler_ = StandardScaler().fit(features) if self.normalize else None
        if self.scaler_ is not None:
            features = self.scaler_.transform(features)
        # Перенос начала координат уменьшает потерю точности при больших сдвигах.
        self._origin = features[0].copy()
        with np.errstate(over="ignore", invalid="ignore"):
            features = features - self._origin
        if not np.isfinite(features).all():
            raise ValueError("Слишком большой диапазон координат; масштабируйте данные.")
        self._samples, inverse, self._counts = np.unique(
            features, axis=0, return_inverse=True, return_counts=True,
        )
        attractors = self._samples.copy()
        converged = np.zeros(len(attractors), dtype=bool)
        self.n_iter_ = 0
        for iteration in range(self.max_iter):
            active = np.flatnonzero(~converged)
            if not len(active):
                break
            for start in range(0, len(active), self.batch_size):
                indices = active[start:start + self.batch_size]
                weights = self._weights(attractors[indices])
                totals = weights.sum(axis=1)
                if np.any(totals == 0):
                    raise ValueError("Численная потеря плотности; увеличьте sigma или масштабируйте данные.")
                updated = (weights / totals[:, None]) @ self._samples
                shifts = np.linalg.norm(updated - attractors[indices], axis=1)
                converged[indices] = shifts <= self.tolerance
                attractors[indices] = updated
            self.n_iter_ = iteration + 1

        if not converged.all():
            warnings.warn("DENCLUE: часть точек не достигла аттрактора за max_iter; "
                          "им присвоен шум (-1). Увеличьте max_iter.", RuntimeWarning, stacklevel=2)
        density = self._density(attractors)
        valid = np.flatnonzero(converged & (density >= self.xi))
        labels = np.full(len(attractors), -1, dtype=np.intp)
        if len(valid):
            modes = attractors[valid]
            tree = cKDTree(modes)
            parents = np.arange(len(modes))

            def root(index):
                """Находит компоненту связности с уплотнением пути."""
                while parents[index] != index:
                    parents[index] = parents[parents[index]]
                    index = parents[index]
                return index

            for index, mode in enumerate(modes):
                for neighbor in tree.query_ball_point(mode, self.merge_radius):
                    if neighbor <= index:
                        continue
                    left, right = root(index), root(neighbor)
                    if left != right and self._connected(mode, modes[neighbor]):
                        parents[right] = left
            components = np.array([root(i) for i in range(len(modes))])
            next_label = 0
            for component in np.unique(components):
                indices = valid[components == component]
                if self._counts[indices].sum() >= self.min_cluster_size:
                    labels[indices] = next_label
                    next_label += 1

        self.labels_ = labels[inverse]
        # Аттракторы в координатах после опционального StandardScaler.
        self.attractors_ = (attractors + self._origin)[inverse]
        self.density_ = density[inverse]
        self.converged_ = converged[inverse]
        return self

    def fit_predict(self, data):
        """
        Выполняет кластеризацию и возвращает метки.

        Parameters:
        -----------
        data : array-like
            Массив точек в формате (n_samples, n_features).

        Returns:
        --------
        ndarray, shape (n_samples,)
            Метка кластера для каждой точки. Шум обозначается меткой -1.
        """
        return self.fit(data).labels_


@AlgorithmStrategiesManager.register('denclue')
class DenclueStrategy(AlgorithmStrategy):
    """Стратегия кластеризации методом DENCLUE."""

    params = {
        'sigma': AlgorithmStrategyParam('Ширина гауссовского ядра', float, 0.5, description='Положительный масштаб влияния точки в единицах признаков.', min=0, step=0.01, max=100.0),
        'xi': AlgorithmStrategyParam('Минимальная плотность', float, 0.01, description='От 0 до 1: порог среднего гауссовского влияния в аттракторе.', min=0, step=0.01, max=100.0),
        'tolerance': AlgorithmStrategyParam('Допуск сходимости', float, 0.0001, description='Положительный порог евклидова перемещения аттрактора.', min=0, step=0.0001, max=100.0),
        'max_iter': AlgorithmStrategyParam('Максимальное число итераций', int, 200, description='Положительный лимит; несошедшиеся точки получают метку -1.', min=0, step=1, max=100),
        'merge_radius': AlgorithmStrategyParam('Радиус объединения аттракторов', float, 0.5, description='Положительный радиус поиска соседних аттракторов; между ними проверяется плотность.', min=0, step=0.01, max=100.0),
        'min_cluster_size': AlgorithmStrategyParam('Минимальный размер кластера', int, 1, description='Кластеры меньшего размера считаются шумом. Не меньше 1.', min=0, step=1, max=100),
        'normalize': AlgorithmStrategyParam('Нормализовать данные', bool, False, description='StandardScaler перед кластеризацией; sigma и радиус задаются в новом масштабе.'),
        'batch_size': AlgorithmStrategyParam('Размер блока вычислений', int, 128, description='Число одновременно обрабатываемых точек; ограничивает память, не размер выборки.', min=0, step=1, max=1280),
    }

    description = AlgorithmStrategyDescription(
        name='DENCLUE', text_description='Гауссовская плотность, аттракторы и выделение шума',
        features=AlgorithmStrategyFeatures(
            category='Density',
            publication_year=1998,
            large_dataset=True,
            high_dimensional=True,
            stream_data=False,
            spatial_data=True,
            handling_noise=True,
            arbitrary_shape=True,
            sequence_independent=False,
            scalability='Intermediate',
            parameters=1,
            time_complexity='O(n²)',
            time_complexity_class='High',
            data_type='Numerical',
        ),
    )

    def _cluster(self, data, params):
        """Запускает DENCLUE и возвращает метки кластеров."""
        return DENCLUE(**{name: params[name] for name in self.params}).fit_predict(data)

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        """
        Кластеризация точек методом DENCLUE.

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
        Кластеризация изображения методом DENCLUE.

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
