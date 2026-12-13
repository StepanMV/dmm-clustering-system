"""
PreDeCon Clustering Algorithm Implementation
Автор: Тихонюк Д.А. [dimatihmkvkn123@outlook.com]
Последнее обновление: 2026-12-13

Кластеризация методом PreDeCon (Subspace Preference Weighted Density Connected Clustering)
на основе predecon-exioreed.

Алгоритм основан на концепции DBSCAN и учитывает локальную значимость
признаков при формировании кластеров:

1. Для каждой точки определяется евклидова epsilon-окрестность.
2. Вычисляется локальная дисперсия признаков.
3. Признаки с малой дисперсией получают повышенный вес.
4. Определяются ядерные точки с учётом взвешенных окрестностей и предпочтительной размерности.
5. Формируются кластеры на основе плотностной связности, остальные точки обозначаются как шум (-1).

Особенности и ограничения:
- Учитывается сама точка при вычислении локальных дисперсий и определении ядерных точек;
- Поддерживается нулевой порог локальной дисперсии;
- Взвешенные окрестности вычисляются без построения полной матрицы попарных расстояний;
- Не требует заранее задавать количество кластеров;
- Учитывает различную значимость признаков для разных групп точек;
- Чувствителен к выбору гиперпараметров и масштабу данных;
- Поддерживает опциональную стандартизацию признаков;
- Может быть вычислительно затратным на больших наборах данных;
- Для изображений с количеством пикселей более 2500 применяется подвыборка с 
последующим приближённым назначением меток остальным пикселям методом KNN.

Источник библиотечной реализации: https://github.com/exioReed/PreDeCon

Библиотека: predecon-exioreed==0.1.1
"""

import numpy as np
import pandas as pd

from predecon import PreDeCon # Copyright (c) 2020 Maximilian Kaulmann
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.core.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures

class PreDeConClustering:
    """
    Обертка над библиотечной реализацией PreDeCon из predecon-exioreed

    Принимает многомерные данные, выполняет плотностную кластеризацию
    с учётом локально предпочтительных признаков и возвращает метки.
    Использует вложенный класс PreDeConFix для исправления и оптимизации
    отдельных этапов библиотечного алгоритма.

    Parameters
    ----------
    eps : float, default=0.9
        Радиус окрестности точки.

    min_samples : int, default=5
        Минимальное количество точек во взвешенной окрестности ядра,
        включая саму рассматриваемую точку.

    max_dimensions : int, default=2
        Максимальное количество предпочтительных измерений.

    variance_thres : float, default=0.002
        Порог локальной дисперсии признаков.

    kappa : float, default=10.0
        Коэффициент увеличения веса предпочтительных признаков.

    n_jobs : int, default=1
        Число параллельных заданий при поиске евклидовых соседей.
    """
    class PreDeConFix(PreDeCon):
        """
        Корректировки библиотечной реализации PreDeCon

        Класс наследуется от PreDeCon из predecon-exioreed==0.1.1.
        Конструктор и вычисление векторов предпочтений используются
        из исходной библиотеки.

        Основные изменения:
        - Включение самой точки в её окрестность при вычислении
          локальных дисперсий и определении ядерных точек.
        - Поддержка нулевого порога локальной дисперсии.
        - Вычисление взвешенных окрестностей без построения полной
          матрицы попарных расстояний.
        - Формирование кластеров с помощью обхода в глубину.
        """

        def _validate_params(self) -> None:
            """
            Проверяет корректность гиперпараметров библиотечной модели

            В отличие от исходной проверки допускает нулевой порог
            локальной дисперсии и требует kappa > 1, что необходимо
            для поиска взвешенных соседей в евклидовой окрестности.

            Raises
            ------
            ValueError
                Если значение параметра выходит за допустимые границы.
            """
            if not np.isfinite(self.eps) or self.eps <= 0:
                raise ValueError('eps must be positive')
            if self.min_samples < 1:
                raise ValueError('min_samples must be >= 1')
            if self.max_dimensions < 1:
                raise ValueError('max_dimensions must be >= 1')
            if not np.isfinite(self.variance_thres) or self.variance_thres < 0:
                raise ValueError('variance_thres must be >= 0')
            if not np.isfinite(self.kappa) or self.kappa <= 1:
                raise ValueError('kappa must be > 1')

        def _neighborhood_variances(self, X: pd.DataFrame) -> np.ndarray:
            """
            Вычисляет локальную дисперсию каждого признака для каждой точки.

            В соответствии с определением 1 оригинальной статьи
            сумма квадратов отклонений считается относительно самой
            точки и делится на размер её евклидовой окрестности.

            Parameters
            ----------
            X : pandas.DataFrame, shape (n_samples, n_features)
                Исходные данные для кластеризации.

            Returns
            -------
            ndarray, shape (n_samples, n_features)
                Локальные дисперсии признаков.
            """
            features = X.values
            neighbors = NearestNeighbors(radius=self.eps, metric='l2', n_jobs=self.n_jobs)
            neighbors.fit(features)
            # Учитываем саму точку в её окрестности
            neighborhoods = neighbors.radius_neighbors(features, return_distance=False)
            # Сохраняем окрестности для вычисления взвешенных расстояний
            self._euclidean_neighborhoods = neighborhoods
            variances = np.zeros(features.shape)
            for i in range(len(features)):
                indices = neighborhoods[i]
                differences = features[indices] - features[i]
                variances[i] = (np.square(differences).sum(axis=0) / len(indices))
            return variances

        def _weighted_neighborhoods(self, X: pd.DataFrame) -> np.ndarray:
            """
            Вычисляет предпочтительно-взвешенные окрестности точек.

            При kappa > 1 взвешенное расстояние не меньше евклидова.
            Поэтому достаточно рассматривать только точки, входящие
            в ранее найденные евклидовы окрестности.

            Parameters
            ----------
            X : pandas.DataFrame, shape (n_samples, n_features)
                Исходные данные для кластеризации.

            Returns
            -------
            ndarray, shape (n_samples,), dtype object
                Массив индексов взвешенных соседей для каждой точки.
            """
            features = X.values
            weights = self.subs_pref_
            neighborhoods = np.empty(len(features), dtype=object)
            for i in range(len(features)):
                # Рассматриваем только потенциальных соседей
                indices = self._euclidean_neighborhoods[i]
                differences = np.square(features[indices] - features[i])
                # Квадраты расстояний с весами рассматриваемой точки
                dist_p = np.sum(differences * weights[i], axis=1)
                # Квадраты расстояний с весами соседних точек
                dist_q = np.sum(differences * weights[indices], axis=1)
                # Уравнивание расстояний по максимуму
                distances = np.sqrt(np.maximum(dist_p, dist_q))
                # Оставляем соседей в пределах eps
                neighborhoods[i] = indices[distances <= self.eps]
            return neighborhoods

        def fit(self, X: pd.DataFrame) -> 'PreDeConClustering.PreDeConFix':
            """
            Выполняет кластеризацию с учётом внесённых корректировок.

            Определяет локальные дисперсии, векторы предпочтений,
            взвешенные окрестности и ядерные точки. Затем формирует
            кластеры по условиям предпочтительно-взвешенной достижимости.

            Parameters
            ----------
            X : pandas.DataFrame, shape (n_samples, n_features)
                Непустой набор данных, подготовленный внешней обёрткой.

            Returns
            -------
            PreDeConClustering.PreDeConFix
                Обученная модель с метками кластеров в labels_.
                Шумовые точки имеют метку -1.

            Notes
            -----
            Полная матрица расстояний dist_p_ не создаётся.
            """
            self._validate_params()
            # Вычисление локальных дисперсий
            self.nh_variance_ = self._neighborhood_variances(X)
            # Вычисление векторов предпочтений методом исходной библиотеки
            self.subs_pref_ = self._subspace_preferences(X)
            # Вычисление взвешенных окрестностей
            self.weighted_neighborhoods_ = self._weighted_neighborhoods(X)
            # Количество соседей каждой точки
            nh_size = np.array([len(nh) for nh in self.weighted_neighborhoods_])
            # Количество предпочтительных признаков
            p_dim = np.count_nonzero(self.nh_variance_ <= self.variance_thres, axis=1)
            # Определение ядерных точек
            self.core_samples_ = ((p_dim <= self.max_dimensions) & (nh_size >= self.min_samples))
            self.core_sample_indices_ = np.where(self.core_samples_)[0]
            # Изначально все точки считаются шумом
            self.labels_ = np.full(X.shape[0], -1, dtype=int)
            cur_label = 0
            # Формирование кластеров методом обхода в глубину
            for point in self.core_sample_indices_:
                if self.labels_[point] != -1:
                    continue
                self.labels_[point] = cur_label
                stack = [point]
                while stack:
                    current = stack.pop()
                    for neighbor in self.weighted_neighborhoods_[current]:
                        if self.labels_[neighbor] != -1:
                            continue
                        # Проверяем условие предпочтительной размерности
                        if p_dim[neighbor] > self.max_dimensions:
                            continue
                        self.labels_[neighbor] = cur_label
                        # Продолжаем расширение только из ядерных точек
                        if self.core_samples_[neighbor]:
                            stack.append(neighbor)
                cur_label += 1
            return self

    def __init__(self, eps: float = 0.9, min_samples: int = 5, max_dimensions: int = 2,
        variance_thres: float = 0.002, kappa: float = 10.0, n_jobs: int = 1) -> None:
        self.eps = float(eps)
        self.min_samples = int(min_samples)
        self.max_dimensions = int(max_dimensions)
        self.variance_thres = float(variance_thres)
        self.kappa = float(kappa)
        self.n_jobs = int(n_jobs)
        self.labels_ = None
        self.model_ = None
        self._validate_params()

    def _validate_params(self) -> None:
        """
        Проверяет корректность гиперпараметров алгоритма.

        Raises
        ------
        ValueError
            Если значение параметра выходит за допустимые границы.
        """
        if not np.isfinite(self.eps) or self.eps <= 0:
            raise ValueError('eps должен быть конечным положительным числом')
        if self.min_samples < 1:
            raise ValueError('min_samples должен быть >= 1')
        if self.max_dimensions < 1:
            raise ValueError('max_dimensions должен быть >= 1')
        if not np.isfinite(self.variance_thres) or self.variance_thres < 0:
            raise ValueError('variance_thres должен быть конечным числом >= 0')
        if not np.isfinite(self.kappa) or self.kappa <= 1:
            raise ValueError('kappa должен быть конечным числом > 1')
        if self.n_jobs < 1:
            raise ValueError('n_jobs должен быть >= 1')

    @staticmethod
    def _prepare_features(data: np.ndarray) -> np.ndarray:
        """
        Приводит входные данные к массиву (n_samples, n_features).

        Parameters
        ----------
        data : array-like
            Точки или пиксели изображения.

            Поддерживаются:
            - одномерный массив признаков;
            - двумерный массив (n_samples, n_features);
            - трёхмерный массив (height, width, channels)

            Context фреймворка самостоятельно транспонирует
            входные данные при кластеризации точек.

        Returns
        -------
        ndarray, shape (n_samples, n_features)
            Подготовленный массив признаков типа float64.
        """
        features = np.asarray(data, dtype=np.float64)
        if features.ndim == 1:
            features = features.reshape(-1, 1)
        elif features.ndim == 3:
            features = features.reshape(-1, features.shape[-1])
        elif features.ndim != 2:
            raise ValueError('Данные должны иметь размерность 1, 2 или 3')
        if features.shape[1] == 0:
            raise ValueError('Во входных данных нет признаков')
        if not np.isfinite(features).all():
            raise ValueError('Входные данные содержат NaN или бесконечность')
        return features

    def fit(self, X: np.ndarray) -> 'PreDeConClustering':
        """
        Выполняет кластеризацию данных алгоритмом PreDeCon.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Массив точек для кластеризации.

        Returns
        -------
        self
            Обученный объект с атрибутом labels_.

        Атрибут labels_ содержит номер кластера для каждой точки.
        Метка -1 означает, что точка определена как шум.
        """
        features = self._prepare_features(X)
        if features.shape[0] == 0:
            self.labels_ = np.empty(0, dtype=np.int32)
            self.model_ = None
            return self
        # Библиотека использует X.values, поэтому преобразуем массив NumPy в pandas.DataFrame
        frame = pd.DataFrame(features)
        # Создаём модель PreDeCon с внесёнными корректировками
        model = self.PreDeConFix(eps=self.eps, min_samples=self.min_samples, max_dimensions=self.max_dimensions,
            variance_thres=self.variance_thres, kappa=self.kappa, n_jobs=self.n_jobs)
        model.fit(frame)
        # Получаем метки кластеров
        labels = np.asarray(model.labels_, dtype=np.int32).reshape(-1)
        if labels.size != features.shape[0]:
            raise RuntimeError('PreDeCon вернул неправильное число меток')
        self.model_ = model
        self.labels_ = labels
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Выполняет кластеризацию и возвращает метки точек.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Массив признаков.

        Returns
        -------
        ndarray, shape (n_samples,)
            Метки кластеров. Шум обозначается как -1.
        """
        return self.fit(X).labels_

@StrategiesManager.registerStrategy('predecon', 'PreDeCon',
    'Density Connected Clustering with Local Subspace Preferences (predecon-exioreed)')
class ConcreteStrategyPreDeCon(Strategy):
    """
    Стратегия кластеризации PreDeCon на основе predecon-exioreed
    с корректировками и оптимизацией библиотечной реализации.

    Алгоритм использует локальные предпочтения по признакам
    для выделения плотностно-связанных кластеров.

    Влияние гиперпараметров:

    eps (epsilon):
        Радиус поиска соседей.
        Увеличение eps позволяет учитывать более удалённые точки,
        что может приводить к объединению кластеров.
        Уменьшение eps может увеличить количество шумовых точек.

    min_samples (mu):
        Минимальное количество точек во взвешенной окрестности ядра,
        включая саму рассматриваемую точку.
        При увеличении параметра требования к плотности становятся
        строже, поэтому часть точек может определяться как шум.

    max_dimensions (lambda):
        Максимальное количество предпочтительных измерений,
        допустимое для ядерной точки.
        Меньшее значение усиливает ограничение на число
        локально предпочтительных признаков.

    variance_thres (delta):
        Порог локальной дисперсии признаков.
        Если дисперсия не превышает этот порог,
        признак получает увеличенный вес.
        Изменение параметра влияет на выбор предпочтительных
        признаков и итоговое расстояние между точками.

    kappa:
        Коэффициент увеличения веса предпочтительных признаков.
        Чем больше kappa, тем сильнее различия по таким признакам
        влияют на вычисляемое расстояние.

    n_jobs:
        Число параллельных заданий при поиске евклидовых соседей.
        Вычисление взвешенных окрестностей выполняется последовательно.

    normalize:
        Стандартизация признаков перед кластеризацией.
        Помогает работать с признаками разного масштаба,
        но изменяет интерпретацию eps и variance_thres.

    Особенности интеграции:
    - Поддерживает кластеризацию точек через Context.
    - Поддерживает кластеризацию пикселей по цветовым признакам,
      без учёта их пространственного расположения.
    - Для больших изображений применяется подвыборка,
      после чего метки переносятся с помощью kNN.
    """

    # Максимальное количество пикселей для запуска алгоритма
    # При превышении лимита используется подвыборка
    IMAGE_MAX_SAMPLES = 2500

    @classmethod
    def _setupParams(cls) -> None:
        """Инициализирует параметры алгоритма, отображаемые в GUI."""
        cls._addParam(
            'eps',
            'Радиус окрестности (epsilon)',
            StrategyParamType.UFloating,
            """
            (Epsilon) Радиус первоначального поиска соседей.
            Чем больше eps, тем больше точек может попадать
            в локальную окрестность, это влияет на плотность
            и формирование итоговых кластеров.
            Значение должно быть строго больше 0!
            """,
            0.3345
        )
        cls._addParam(
            'min_samples',
            'Минимум соседей (mu)',
            StrategyParamType.UNumber,
            """
            (Mu) Минимальное количество точек
            в предпочтительно-взвешенной окрестности ядра,
            включая саму рассматриваемую точку.
            При увеличении параметра требования к плотности
            повышаются, что может приводить к увеличению шума.
            Значение должно быть не меньше 1!
            """,
            5
        )
        cls._addParam(
            'max_dimensions',
            'Максимум предпочтительных измерений (lambda)',
            StrategyParamType.UNumber,
            """
            (Lambda) Максимальное количество локально
            предпочтительных признаков для ядерной точки.
            Параметр ограничивает число измерений
            с небольшой локальной дисперсией.
            Значение должно быть не меньше 1!
            """,
            6
        )
        cls._addParam(
            'variance_thres',
            'Порог локальной дисперсии (delta)',
            StrategyParamType.UFloating,
            """
            (Delta) Порог локальной дисперсии признаков.
            Если дисперсия признака в окрестности точки
            не превышает delta, этот признак считается
            предпочтительным и получает повышенный вес.
            Значение должно быть неотрицательным!
            """,
            0.0205
        )
        cls._addParam(
            'kappa',
            'Вес предпочтительных признаков (kappa)',
            StrategyParamType.UFloating,
            """
            (Kappa) Коэффициент увеличения веса
            локально предпочтительных признаков.
            Чем больше значение kappa, тем сильнее
            различия по предпочтительным признакам
            влияют на вычисляемое расстояние.
            Значение должно быть строго больше 1!
            """,
            11.0
        )
        cls._addParam(
            'n_jobs',
            'Количество параллельных заданий',
            StrategyParamType.UNumber,
            """
            (Number of jobs) Количество параллельных заданий
            при поиске евклидовых соседей.
            Вычисление взвешенных окрестностей выполняется
            последовательно.
            Значение должно быть не меньше 1!
            """,
            1
        )
        cls._addParam(
            'normalize',
            'Стандартизировать признаки',
            StrategyParamType.Bool,
            """
            (Normalize) Применять StandardScaler
            перед кластеризацией.
            Позволяет привести признаки к сопоставимому
            масштабу при работе с многомерными данными.
            При нормализации изменяется масштаб расстояний
            и локальных дисперсий признаков!
            """,
            True
        )

    description = AlgorithmStrategyDescription(
        name='PreDeCon', text_description='Плотностная кластеризация в локальных предпочтительных подпространствах.',
        features=AlgorithmStrategyFeatures(
            category='Density',
            publication_year=2004,
            large_dataset=True,
            high_dimensional=False,
            stream_data=False,
            spatial_data=False,
            handling_noise=True,
            arbitrary_shape=True,
            sequence_independent=True,
            scalability='Low',
            parameters=4,
            time_complexity='O(d n²)',
            time_complexity_class='High',
            data_type='Numerical',
        ),
    )
        
    @staticmethod
    def _make_model(params: dict) -> PreDeConClustering:
        """
        Создаёт объект PreDeConClustering с параметрами из GUI.

        Parameters
        ----------
        params : StrategyRunConfig
            Параметры запуска стратегии.

        Returns
        -------
        PreDeConClustering
            Настроенный объект алгоритма.
        """
        return PreDeConClustering(
            eps=float(params['eps']),
            min_samples=int(params['min_samples']),
            max_dimensions=int(params['max_dimensions']),
            variance_thres=float(params['variance_thres']),
            kappa=float(params['kappa']),
            n_jobs=int(params['n_jobs']),
        )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        """
        Кластеризация изображения методом PreDeCon.
        Если количество пикселей превышает IMAGE_MAX_SAMPLES,
        алгоритм выполняется на равномерной подвыборке.
        Затем с помощью KNeighborsClassifier метки кластеров
        переносятся с подвыборки на остальные пиксели.

        Parameters
        ----------
        pixels : ndarray
            Массив пикселей изображения.

        params : StrategyRunConfig
            Параметры запуска стратегии.

        Returns
        -------
        ndarray, shape (n_samples,)
            Метка кластера для каждого пикселя.
        """
        pixels = PreDeConClustering._prepare_features(pixels)
        n_samples = len(pixels)
        if n_samples == 0:
            return np.empty(0, dtype=np.int32)
        # Для больших изображений используем равномерную подвыборку
        use_sample = n_samples > self.IMAGE_MAX_SAMPLES
        if use_sample:
            indices = np.linspace(
                0,
                n_samples - 1,
                num=self.IMAGE_MAX_SAMPLES,
                dtype=np.intp,
            )
            sample = pixels[indices]
        else:
            indices = None
            sample = pixels
        # Опциональная стандартизация цветовых признаков
        if bool(params['normalize']):
            scaler = StandardScaler().fit(sample)
            sample = scaler.transform(sample)
            if use_sample:
                pixels = scaler.transform(pixels)
        # Запуск PreDeCon на подготовленных данных
        sample_labels = self._make_model(params).fit_predict(sample)
        if not use_sample:
            return sample_labels
        # Приближённое назначение меток всем пикселям по ближайшим соседям из исходной подвыборки
        knn = KNeighborsClassifier(
            n_neighbors=min(3, len(sample)),
            weights='distance',
        )
        knn.fit(sample, sample_labels)
        labels = np.asarray(knn.predict(pixels), dtype=np.int32)
        # Сохраняем метки точек, участвовавших непосредственно в кластеризации
        labels[indices] = sample_labels
        return labels

    def clastering_points(self, points: np.ndarray, params: StrategyRunConfig) -> np.ndarray:
        """
        Кластеризация точек методом PreDeCon.

        Parameters
        ----------
        points : ndarray
            Массив точек формы (n_samples, n_features).
        params : StrategyRunConfig
            Параметры запуска стратегии.

        Returns
        -------
        ndarray, shape (n_samples,)
            Метки кластеров для всех точек
            Шумовые точки имеют метку -1.
        """
        points = PreDeConClustering._prepare_features(points)
        if len(points) == 0:
            return np.empty(0, dtype=np.int32)
        # Стандартизация признаков при включённой настройке
        if bool(params['normalize']):
            points = StandardScaler().fit_transform(points)
        # Выполнение кластеризации и возврат меток
        return self._make_model(params).fit_predict(points)
