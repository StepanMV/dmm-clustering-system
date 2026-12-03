"""
PreDeCon Clustering Algorithm Implementation
Автор: Тихонюк Д.А. [dimatihmkvkn123@outlook.com]
Последнее обновление: 2026-11-29

Кластеризация методом PreDeCon (Preference Density Connected Clustering)
на основе predecon-exioreed.

Алгоритм основан на DBSCAN и учитывает локальную значимость
признаков при формировании кластеров:
1. Для каждой точки определяется epsilon-окрестность.
2. Вычисляется локальная дисперсия признаков.
3. Признаки с малой дисперсией получают повышенный вес.
4. Определяются ядровые точки с учётом взвешенных расстояний.
5. Формируются кластеры на основе плотностной связности, остальные точки обозначаются как шум (-1).

Особенности и ограничения:
- Не требует заранее задавать количество кластеров;
- Учитывает различную значимость признаков для разных групп точек;
- Чувствителен к выбору гиперпараметров и масштабу данных;
- Поддерживает опциональную стандартизацию признаков;
- Может быть вычислительно затратным на больших наборах данных;
- Для больших изображений применяется подвыборка с последующим назначением меток методом KNN.

Источник:
https://github.com/exioReed/PreDeCon

Библиотека: predecon-exioreed==0.1.1
"""

import numpy as np
import pandas as pd

from predecon import PreDeCon
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from ClusteringMethods.ClasteringAlgorithms import (
    Strategy,
    StrategyParamType,
    StrategyRunConfig,
    StrategiesManager
)

class PreDeConClustering:
    """
    Класс кластеризации с использованием PreDeCon из predecon-exioreed.
    Принимает многомерные данные, выполняет плотностную кластеризацию
    с учетом локально предпочтительных признаков и возвращает метки

    Parameters:
    -----------
    eps : float, default=0.9
        Радиус окрестности точки

    min_samples : int, default=5
        Минимальное количество точек для образования ядра кластера

    max_dimensions : int, default=2
        Максимальное количество предпочтительных измерений

    variance_thres : float, default=0.002
        Порог локальной дисперсии признаков

    kappa : float, default=10.0
        Коэффициент увеличения веса предпочтительных признаков

    n_jobs : int, default=1
        Число параллельных заданий при выполнении алгоритма
    """

    def __init__(self, eps: float = 0.9, min_samples: int = 5, max_dimensions: int = 2, 
                 variance_thres: float = 0.002, kappa: float = 10.0, n_jobs: int = 1):
        self.eps = float(eps)
        self.min_samples = int(min_samples)
        self.max_dimensions = int(max_dimensions)
        self.variance_thres = float(variance_thres)
        self.kappa = float(kappa)
        self.n_jobs = int(n_jobs)
        self.labels_ = None
        self.model_ = None
        self._validate_params()

    def _validate_params(self):
        """
        Проверяет корректность гиперпараметров алгоритма

        Raises:
        -------
        ValueError
            Если значение параметра выходит за допустимые границы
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
        Приводит входные данные к массиву (n_samples, n_features)

        Parameters:
        -----------
        data : array-like
            Точки или пиксели изображения

            Поддерживаются:
            - одномерный массив признаков;
            - двумерный массив (n_samples, n_features);
            - трёхмерный массив (height, width, channels)

            Context фреймворка самостоятельно транспонирует
            входные данные при кластеризации точек

        Returns:
        --------
        ndarray, shape (n_samples, n_features)
            Подготовленный массив признаков типа float64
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

    def fit(self, X: np.ndarray):
        """
        Выполняет кластеризацию данных алгоритмом PreDeCon

        Parameters:
        -----------
        X : ndarray, shape (n_samples, n_features)
            Массив точек для кластеризации

        Returns:
        --------
        self
            Обученный объект с атрибутом labels_

        Атрибут labels_ содержит номер кластера для каждой точки
        Метка -1 означает, что точка определена как шум
        """
        features = self._prepare_features(X)
        if features.shape[0] == 0:
            self.labels_ = np.empty(0, dtype=np.int32)
            self.model_ = None
            return self
        # Библиотека predecon-exioreed использует X.values, поэтому преобразуем NumPy-массив в pandas.DataFrame
        frame = pd.DataFrame(features)
        # Создание PreDeCon модели с заданными параметрами
        model = PreDeCon(eps=self.eps, min_samples=self.min_samples, max_dimensions=self.max_dimensions,
            variance_thres=self.variance_thres, kappa=self.kappa, n_jobs=self.n_jobs)
        model.fit(frame) # выполнение кластеризации
        labels = np.asarray(model.labels_, dtype=np.int32).reshape(-1) # получение меток класса
        if labels.size != features.shape[0]:
            raise RuntimeError('PreDeCon вернул неправильное число меток')
        self.model_ = model
        self.labels_ = labels
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Выполняет кластеризацию и возвращает метки точек

        Parameters:
        -----------
        X : ndarray, shape (n_samples, n_features)
            Массив признаков

        Returns:
        --------
        ndarray, shape (n_samples,)
            Метки кластеров. Шум обозначается как -1
        """
        return self.fit(X).labels_

@StrategiesManager.registerStrategy('predecon','PreDeCon',
    'Density Connected Clustering with Local Subspace Preferences (predecon-exioreed)')
class ConcreteStrategyPreDeCon(Strategy):
    """
    Стратегия кластеризации PreDeCon из библиотеки predecon-exioreed

    Алгоритм использует локальные предпочтения по признакам
    для выделения плотностно-связанных кластеров

    Влияние гиперпараметров:

    eps (epsilon):
        Радиус поиска соседей.
        Увеличение eps позволяет учитывать более удаленные точки,
        что может приводить к объединению кластеров.
        Уменьшение eps может увеличить количество шумовых точек

    min_samples (mu):
        Минимальное число соседей для формирования ядра.
        При увеличении параметра требования к плотности становятся
        строже, поэтому часть точек может определяться как шум

    max_dimensions (lambda):
        Максимальное количество предпочтительных измерений,
        допустимое для ядровой точки.
        Меньшее значение усиливает ограничение на число
        локально предпочтительных признаков

    variance_thres (delta):
        Порог локальной дисперсии признаков.
        Если дисперсия не превышает этот порог,
        признак получает увеличенный вес.
        Изменение параметра влияет на выбор предпочтительных
        признаков и итоговое расстояние между точками

    kappa:
        Коэффициент увеличения веса предпочтительных признаков.
        Чем больше kappa, тем сильнее различия по таким признакам
        влияют на вычисляемое расстояние

    n_jobs:
        Число параллельных заданий библиотеки PreDeCon.
        Влияет на вычислительную производительность

    normalize:
        Стандартизация признаков перед кластеризацией.
        Помогает работать с признаками разного масштаба,
        но изменяет интерпретацию eps и variance_thres

    Особенности интеграции:
    - Поддерживает кластеризацию точек через Context.
    - Поддерживает кластеризацию пикселей изображений.
    - Для больших изображений применяется подвыборка,
      после чего метки переносятся с помощью kNN
    """

    # Максимальное количество пикселей для запуска алгоритма
    # При превышении лимита используется подвыборка
    IMAGE_MAX_SAMPLES = 1000

    @classmethod
    def _setupParams(cls):
        """Инициализирует параметры алгоритма, отображаемые в GUI"""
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
            1.0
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
            6
        )
        cls._addParam(
            'max_dimensions',
            'Максимум предпочтительных измерений (lambda)',
            StrategyParamType.UNumber,
            """
            (Lambda) Максимальное количество локально
            предпочтительных признаков для ядровой точки.
            Параметр ограничивает число измерений
            с небольшой локальной дисперсией.
            Значение должно быть не меньше 1!
            """,
            3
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
            0.5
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
            10.0
        )
        cls._addParam(
            'n_jobs',
            'Количество параллельных заданий',
            StrategyParamType.UNumber,
            """
            (Number of jobs) Количество параллельных заданий
            при выполнении алгоритма.
            Используется для управления
            вычислительной производительностью.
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
        
    @staticmethod
    def _make_model(params: StrategyRunConfig) -> PreDeConClustering:
        """
        Создает объект PreDeConClustering с параметрами из GUI
        Parameters:
        -----------
        params : StrategyRunConfig
            Параметры запуска стратегии

        Returns:
        --------
        PreDeConClustering
            Настроенный объект алгоритма
        """
        return PreDeConClustering(eps=float(params['eps']), min_samples=int(params['min_samples']),
            max_dimensions=int(params['max_dimensions']), variance_thres=float(params['variance_thres']),
            kappa=float(params['kappa']),n_jobs=int(params['n_jobs']))

    def clastering_image(self, pixels: np.ndarray, params: StrategyRunConfig) -> np.ndarray:
        """
        Кластеризация изображения методом PreDeCon.
        Если количество пикселей превышает IMAGE_MAX_SAMPLES,
        алгоритм выполняется на равномерной подвыборке.
        Затем с помощью KNeighborsClassifier метки кластеров
        переносятся с подвыборки на остальные пиксели

        Parameters:
        -----------
        pixels : ndarray
            Массив пикселей изображения

        params : StrategyRunConfig
            Параметры запуска стратегии

        Returns:
        --------
        ndarray, shape (n_samples,)
            Метка кластера для каждого пикселя
        """
        pixels = PreDeConClustering._prepare_features(pixels)
        n_samples = len(pixels)
        if n_samples == 0:
            return np.empty(0, dtype=np.int32)
        use_sample = n_samples > self.IMAGE_MAX_SAMPLES # если изображение большое, используем подвыборку
        if use_sample:
            indices = np.linspace(0, n_samples - 1, num=self.IMAGE_MAX_SAMPLES, dtype=np.intp)
            sample = pixels[indices]
        else:
            indices = None
            sample = pixels
        if bool(params["normalize"]): # опциональная стандартизация цветовых признаков
            scaler = StandardScaler().fit(sample)
            sample = scaler.transform(sample)
            if use_sample:
                pixels = scaler.transform(pixels)
        sample_labels = self._make_model(params).fit_predict(sample) # запуск PreDeCon на подготовленных данных
        if not use_sample:
            return sample_labels
        # Приближенное назначение меток всем пикселям по ближайшим соседям из исходной подвыборки
        knn = KNeighborsClassifier(n_neighbors=min(3, len(sample)), weights='distance')
        knn.fit(sample, sample_labels)
        labels = np.asarray(knn.predict(pixels), dtype=np.int32)
        # Сохраняем метки точек, участвовавших непосредственно в кластеризации PreDeCon
        labels[indices] = sample_labels
        return labels
    
    def clastering_points(self, points: np.ndarray, params: StrategyRunConfig) -> np.ndarray:
        """
        Кластеризация точек методом PreDeCon

        Parameters:
        -----------
        points : ndarray
            Массив точек формы (n_samples, n_features)
        params : StrategyRunConfig
            Параметры запуска стратегии

        Returns:
        ----------
        ndarray, shape (n_samples,)
            Метки кластеров для всех точек
            Шумовые точки имеют метку -1
        """
        points = PreDeConClustering._prepare_features(points)
        if len(points) == 0:
            return np.empty(0, dtype=np.int32)
        # Нормализация признаков при включеной настройке
        if bool(params["normalize"]):
            points = StandardScaler().fit_transform(points)
        # Выполнение кластеризации и возврат меток
        return self._make_model(params).fit_predict(points)