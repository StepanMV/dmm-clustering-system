"""
MeanShift Algorithm Implementation
Автор: Собиров Тельман Темурович [tel9master@mail.ru]
Последнее обновление: 2026-09-26

Кластеризация методом сдвига среднего (Mean Shift) на базе
sklearn.cluster.MeanShift.

Идея алгоритма: вокруг каждой точки строится "окно" радиуса bandwidth,
затем точка сдвигается в среднее (центр масс) точек, попавших в окно.
Сдвиг повторяется, пока точка не остановится. Так все точки "сползают"
к местам наибольшей плотности данных (модам). Точки, пришедшие в одну
моду, образуют один кластер. Число кластеров определяется автоматически.

Ограничения:
- Сложность алгоритма высокая, поэтому для изображений с числом
  пикселей больше _IMAGE_MAX_SAMPLES модель обучается на выборке,
  а остальные пиксели получают метку ближайшего найденного центра.
- При cluster_all=False точки, не попавшие ни в одно окно, получают
  метку -1 (шум).

Источник:
https://scikit-learn.org/stable/modules/generated/sklearn.cluster.MeanShift.html
"""

import numpy as np
from sklearn.cluster import MeanShift, estimate_bandwidth
from sklearn.preprocessing import StandardScaler

from src.util.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures


_IMAGE_MAX_SAMPLES = 3000
_BANDWIDTH_MAX_SAMPLES = 1000


def _prepare_features(data: np.ndarray) -> np.ndarray:
    """
    Приводит входные данные к массиву (n_samples, n_features).

    Parameters:
    -----------
    data : array-like
        Точки или пиксели. Допускается одномерный вектор
        или транспонированный вид (n_features, n_samples),
        если признаков не больше 10.

    Returns:
    --------
    ndarray, shape (n_samples, n_features)
        Массив признаков типа float64.
    """
    features = np.asarray(data, dtype=np.float64)
    if features.ndim == 1:
        features = features.reshape(-1, 1)
    if features.shape[0] < features.shape[1] and features.shape[0] <= 10:
        features = features.T
    return features


def _maybe_normalize(features: np.ndarray, normalize: bool) -> np.ndarray:
    """
    Стандартизирует признаки, если включена нормализация.

    Parameters:
    -----------
    features : ndarray, shape (n_samples, n_features)
        Исходные признаки.
    normalize : bool
        Если True, применяется StandardScaler.

    Returns:
    --------
    ndarray, shape (n_samples, n_features)
        Нормализованные или исходные признаки.
    """
    if not normalize:
        return features
    return StandardScaler().fit_transform(features)


def _resolve_bandwidth(features: np.ndarray, bandwidth: float, quantile: float) -> float:
    """
    Определяет радиус окна (bandwidth) для MeanShift.

    Если bandwidth задан (> 0), возвращается как есть. Иначе оценивается
    через sklearn.cluster.estimate_bandwidth по квантилю попарных расстояний.
    Если оценка дала 0 (например, много одинаковых точек), используется
    запасное значение на основе разброса данных.

    Parameters:
    -----------
    features : ndarray, shape (n_samples, n_features)
        Подготовленные признаки.
    bandwidth : float
        Радиус окна из GUI. 0 означает автоматическую оценку.
    quantile : float
        Квантиль для estimate_bandwidth, от 0 до 1.

    Returns:
    --------
    float
        Положительный радиус окна.
    """
    if bandwidth > 0.0:
        return float(bandwidth)

    quantile = min(max(float(quantile), 0.01), 1.0)
    estimated = estimate_bandwidth(
        features,
        quantile=quantile,
        n_samples=min(len(features), _BANDWIDTH_MAX_SAMPLES),
        random_state=42
    )
    if estimated > 0.0:
        return float(estimated)

    spread = float(np.max(np.std(features, axis=0)))
    return spread if spread > 0.0 else 1.0


def _create_model(features: np.ndarray, params: dict) -> MeanShift:
    """
    Собирает модель sklearn.cluster.MeanShift по параметрам из GUI.

    Parameters:
    -----------
    features : ndarray, shape (n_samples, n_features)
        Подготовленные признаки (нужны для оценки bandwidth).
    params : dict
        Параметры стратегии.

    Returns:
    --------
    sklearn.cluster.MeanShift
        Необученная модель.
    """
    bandwidth = _resolve_bandwidth(
        features,
        float(params["bandwidth"]),
        float(params["quantile"])
    )
    return MeanShift(
        bandwidth=bandwidth,
        bin_seeding=bool(params["bin_seeding"]),
        min_bin_freq=max(1, int(params["min_bin_freq"])),
        cluster_all=bool(params["cluster_all"]),
        max_iter=max(1, int(params["max_iter"])),
    )


def _fit_predict(features: np.ndarray, params: dict) -> np.ndarray:
    """
    Запускает MeanShift и возвращает метки.

    Parameters:
    -----------
    features : ndarray, shape (n_samples, n_features)
        Подготовленные признаки.
    params : dict
        Параметры стратегии.

    Returns:
    --------
    ndarray, shape (n_samples,)
        Метка кластера для каждой точки (-1 — шум при cluster_all=False).
    """
    if len(features) == 0:
        return np.array([], dtype=np.intp)
    if len(features) == 1:
        return np.array([0], dtype=np.intp)

    return _create_model(features, params).fit_predict(features)


@AlgorithmStrategiesManager.register('meanshift_sk')
class MeanShiftStrategy(AlgorithmStrategy):
    """
    Стратегия кластеризации MeanShift из sklearn.

    Parameters:
    -----------
    bandwidth : float, default=0.0
        Радиус окна. 0 означает автоматическую оценку по quantile.

    quantile : float, default=0.2
        Квантиль попарных расстояний для автоматической оценки bandwidth.
        Меньше значение — меньше окно — больше кластеров.

    bin_seeding : bool, default=False
        Начинать сдвиги не из каждой точки, а из узлов сетки.
        Сильно ускоряет работу на больших данных.

    min_bin_freq : int, default=1
        Минимальное число точек в ячейке сетки, чтобы она стала
        стартовой. Используется только при bin_seeding=True.

    cluster_all : bool, default=True
        Если False, точки вне всех окон получают метку -1 (шум).

    max_iter : int, default=300
        Максимальное число сдвигов для одной стартовой точки.

    normalize : bool, default=True
        Стандартизировать признаки перед кластеризацией.
    """

    params = {
        'bandwidth': AlgorithmStrategyParam('Радиус окна (bandwidth)', float, 0.0, description='Радиус окна, в котором считается среднее при сдвиге точки. Меньше радиус — больше мелких кластеров, больше радиус — меньше крупных кластеров. 0 означает автоматическую оценку по квантилю.', min=0, step=0.01, max=100.0),
        'quantile': AlgorithmStrategyParam('Квантиль для оценки радиуса', float, 0.2, description='Используется, если bandwidth равен 0. Радиус оценивается как среднее расстояние до соседей, попадающих в данную долю выборки. Допустимо от 0 до 1. Рекомендуется: 0.1-0.3.', min=0, step=0.01, max=1.0),
        'bin_seeding': AlgorithmStrategyParam('Стартовые точки по сетке', bool, False, description='Запускать сдвиги не из каждой точки, а из узлов сетки с шагом bandwidth. Сильно ускоряет работу на больших данных.'),
        'min_bin_freq': AlgorithmStrategyParam('Минимум точек в ячейке', int, 1, description='Минимальное число точек в ячейке сетки, чтобы она стала стартовой. Используется только при включённой сетке.', min=0, step=1, max=100),
        'cluster_all': AlgorithmStrategyParam('Кластеризовать все точки', bool, True, description='Если включено, каждая точка относится к ближайшему кластеру. Если выключено, точки вне всех окон получают метку -1 (шум).'),
        'max_iter': AlgorithmStrategyParam('Максимум итераций (T)', int, 300, description='Максимальное число сдвигов для одной стартовой точки. Рекомендуется: 300.', min=0, step=1, max=3000),
        'normalize': AlgorithmStrategyParam('Нормализовать данные', bool, True, description='Стандартизировать признаки перед кластеризацией. Рекомендуется оставить включённым для признаков разного масштаба.'),
    }

    description = AlgorithmStrategyDescription(
        name='MeanShift (SKLearn)', text_description='Кластеризация методом сдвига среднего из sklearn',
        features=AlgorithmStrategyFeatures(
            category='Density',
            publication_year=2002,
            large_dataset=False,
            high_dimensional=False,
            stream_data=False,
            spatial_data=True,
            handling_noise=True,
            arbitrary_shape=True,
            sequence_independent=True,
            scalability='Low',
            parameters=2,
            time_complexity='O(T n²)',
            time_complexity_class='High',
            data_type='Discrete',
        ),
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        """
        Кластеризация изображения методом MeanShift.

        При числе пикселей больше _IMAGE_MAX_SAMPLES модель обучается
        на равномерной выборке, затем все пиксели получают метку
        ближайшего найденного центра (MeanShift.predict).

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
        pixels = _prepare_features(pixels)
        pixels_proc = _maybe_normalize(pixels, bool(params["normalize"]))

        if len(pixels_proc) > _IMAGE_MAX_SAMPLES:
            step = max(1, len(pixels_proc) // _IMAGE_MAX_SAMPLES)
            sample = pixels_proc[::step][:_IMAGE_MAX_SAMPLES]
            model = _create_model(sample, params)
            model.fit(sample)
            return model.predict(pixels_proc)

        return _fit_predict(pixels_proc, params)

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        """
        Кластеризация точек методом MeanShift.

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
        points = _prepare_features(points)
        points_proc = _maybe_normalize(points, bool(params["normalize"]))
        return _fit_predict(points_proc, params)
