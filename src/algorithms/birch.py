from __future__ import annotations
import numpy as np
from inspect import signature
from sklearn.cluster import Birch
from pyclustering.cluster.birch import birch
from pyclustering.container.cftree import measurement_type
from src.core.algorithm_strategy_manager import AlgorithmStrategy, AlgorithmStrategyParam, AlgorithmStrategyDescription, AlgorithmStrategiesManager, AlgorithmStrategyFeatures
from src.algorithms._labels import clusters_to_labels


@AlgorithmStrategiesManager.register('birch_sk')
class SklearnBirchStrategy(AlgorithmStrategy):
    """Метод кластеризации точек с использованием BIRCH из SKLearn.
    """

    params = {
        'n_clusters': AlgorithmStrategyParam('Количество кластеров', int, 3, description='(Number of clusters) Количество кластеров после заключительного этапа кластеризации, на котором подкластеры из листьев рассматриваются как новые образцы', min=0, step=1, max=100),
        'branching_factor': AlgorithmStrategyParam('Коэффициент ветвления', int, 50, description='(Branching factor) Максимальное число CF подкластеров в каждом узле', min=0, step=1, max=100),
        'threshold': AlgorithmStrategyParam('Пороговая величина', float, 0.5, description='(Threshold) Радиус подкластера, полученного путем слияния новой выборки и ближайшего подкластера, должен быть меньше порогового значения', min=0, step=0.01, max=100.0),
        'compute_labels': AlgorithmStrategyParam('Вычисление меток', bool, True, description='(Compute labels) Следует ли вычислять метки для каждого соответствия или нет'),
        'copy': AlgorithmStrategyParam('Copy data', bool, True, description='(Copy data) Следует ли делать копию предоставленных данных или нет'),
    }

    description = AlgorithmStrategyDescription(
        name='BIRCH (SKLearn)', text_description='Иерархическая кластеризация с компактными признаками кластеров и инкрементальным построением дерева.',
        features=AlgorithmStrategyFeatures(
            category='Hierarchical',
            publication_year=1996,
            large_dataset=True,
            high_dimensional=False,
            stream_data=False,
            spatial_data=False,
            handling_noise=True,
            arbitrary_shape=False,
            sequence_independent=True,
            scalability='High',
            parameters=2,
            time_complexity='O(n)',
            time_complexity_class='Low',
            data_type='Numerical',
        ),
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        # Создание и обучение объекта BIRCH
        options = dict(n_clusters=int(params["n_clusters"]), branching_factor=int(params["branching_factor"]),
                       threshold=float(params["threshold"]), compute_labels=bool(params["compute_labels"]))
        if "copy" in signature(Birch).parameters:
            options["copy"] = bool(params["copy"])
        elif params["copy"]:
            pixels = np.array(pixels, copy=True)
        birch1 = Birch(**options)
        birch1.fit(pixels)

        # Получение меток кластеров для каждой точки
        return birch1.predict(pixels)

    def cluster_points(self, points: np.ndarray, params: dict) -> np.ndarray:
        # Создание и обучение объекта BIRCH
        options = dict(n_clusters=int(params["n_clusters"]), branching_factor=int(params["branching_factor"]),
                       threshold=float(params["threshold"]), compute_labels=bool(params["compute_labels"]))
        if "copy" in signature(Birch).parameters:
            options["copy"] = bool(params["copy"])
        elif params["copy"]:
            points = np.array(points, copy=True)
        birch1 = Birch(**options)
        birch1.fit(points)
        # Получение меток кластеров для каждой точки
        if params["compute_labels"]:
            labels = birch1.labels_
        else:
            labels = birch1.predict(points)
        return labels


@AlgorithmStrategiesManager.register('birch_pyc')
class PyclusteringBirchStrategy(AlgorithmStrategy):
    """Метод кластеризации точек с использованием BIRCH из pyclustering.
    """

    params = {
        'n_clusters': AlgorithmStrategyParam('Количество кластеров', int, 3, description='(Number of clusters) Количество кластеров после заключительного этапа кластеризации, на котором подкластеры из листьев рассматриваются как новые образцы', min=0, step=1, max=100),
        'branching_factor': AlgorithmStrategyParam('Коэффициент ветвления', int, 50, description='(Branching factor) Максимальное число CF подкластеров в каждом узле', min=0, step=1, max=100),
        'max_node_entries': AlgorithmStrategyParam('Максимальное количество записей в узлах', int, 200, description='(Maximum number of node entries) Максимальное количество записей, которые могут содержаться в каждом конечном узле CF-дерева', min=0, step=1, max=100),
        'diameter': AlgorithmStrategyParam('Диаметр CF-записи', float, 0.5, description='(CF-entry diameter) Диаметр CF-записи, который используется для конструирования CF-дерева', min=0, step=0.01, max=100.0),
        'type_measurement': AlgorithmStrategyParam('Тип измерения', str, 'Euclidean', description='(Type measurement) Тип измерения, используемого для расчета показателей расстояния', choices=['Euclidean', 'Manhattan', 'Inter', 'Intra', 'Increase']),
        'entry_size_limit': AlgorithmStrategyParam('Предельный размер записей', int, 500, description='(Entry size limit) Максимальное количество записей, которое может быть сохранено в CF-дереве, если оно превышено', min=0, step=1, max=5000),
        'diameter_multiplier': AlgorithmStrategyParam('Множитель диаметра', float, 1.5, description='Множитель, который используется для увеличения диаметра при превышении "Предельного размера записей".', step=0.01, max=100.0),
        'ccore': AlgorithmStrategyParam('Использовать C++', bool, True, description='Если истинно, тогда используется C++ часть библиотеки для обработки'),
    }

    description = AlgorithmStrategyDescription(
        name='BIRCH (PyClustering)', text_description='Иерархическая кластеризация BIRCH с построением дерева компактных признаков.',
        features=AlgorithmStrategyFeatures(
            category='Hierarchical',
            publication_year=1996,
            large_dataset=True,
            high_dimensional=False,
            stream_data=False,
            spatial_data=False,
            handling_noise=True,
            arbitrary_shape=False,
            sequence_independent=True,
            scalability='High',
            parameters=2,
            time_complexity='O(n)',
            time_complexity_class='Low',
            data_type='Numerical',
        ),
    )

    def cluster_image(self, pixels: np.ndarray, params: dict) -> np.ndarray:
        typeMeasurement = self.TYPE(params["type_measurement"])
        instance = birch(data=np.asarray(pixels).tolist(), number_clusters=int(params["n_clusters"]), branching_factor=int(params["branching_factor"]),
                         max_node_entries=int(params["max_node_entries"]), diameter=float(params["diameter"]), type_measurement=typeMeasurement,
                         entry_size_limit=int(params["entry_size_limit"]), diameter_multiplier=float(params["diameter_multiplier"]), ccore=bool(params["ccore"]))
        instance.process()
        return np.array(clusters_to_labels(instance.get_clusters()))

    def cluster_points(self, points, params):
        typeMeasurement = self.TYPE(params["type_measurement"])
        instance = birch(data=points.tolist(), number_clusters=int(params["n_clusters"]), branching_factor=int(params["branching_factor"]),
                         max_node_entries=int(params["max_node_entries"]), diameter=float(params["diameter"]), type_measurement=typeMeasurement,
                         entry_size_limit=int(params["entry_size_limit"]), diameter_multiplier=float(params["diameter_multiplier"]), ccore=bool(params["ccore"]))
        instance.process()
        return np.array(clusters_to_labels(instance.get_clusters()))


    def TYPE(self, param: str):
        """Метод, определяющий тип метрики для BIRCH из pyclustering.

        Параметры:
            param (str): Название метрики, выбранное пользователем.

        Возвращает:
            int: Тип метрики для алгоритма кластеризации.
        """
        
        match param:
            case 'Euclidean':
                type = measurement_type.CENTROID_EUCLIDEAN_DISTANCE
            case 'Manhattan':
                type = measurement_type.CENTROID_MANHATTAN_DISTANCE
            case 'Inter':
                type = measurement_type.AVERAGE_INTER_CLUSTER_DISTANCE
            case 'Intra':
                type = measurement_type.AVERAGE_INTRA_CLUSTER_DISTANCE
            case 'Increase':
                type = measurement_type.VARIANCE_INCREASE_DISTANCE
            case _:
                type = measurement_type.CENTROID_EUCLIDEAN_DISTANCE
        return type

