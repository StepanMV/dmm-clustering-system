from __future__ import annotations
from abc import ABC, abstractmethod

from dataclasses import dataclass
from enum import Enum, auto
import re
import ctypes

import numpy as np                      # pip install numpy
from pyclustering.cluster.birch import birch
from pyclustering.cluster.cure import cure
from pyclustering.cluster.rock import rock
from pyclustering.cluster.bang import bang

from pyclustering.container.cftree import measurement_type
from sklearn.cluster import Birch       # pip install sklearn-learn
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.cluster import SpectralBiclustering
from sklearn.cluster import SpectralClustering
from sklearn.cluster import OPTICS
from sklearn.mixture import GaussianMixture 

from sklearn.preprocessing import StandardScaler

from skfuzzy.cluster import cmeans

from typing import Dict, List


@dataclass
class StrategyParam:
    ui_name: str
    param_type: StrategyParamType
    switches: List[str]
    description: str
    default_value: int | float | str | bool


class StrategyRunConfig:
    _values: Dict[str, int | float | str | bool]

    def __init__(self, params: Dict[str, StrategyParam]):
        self._params = params
        self._values = dict()

    @property
    def params(self):
        return self._params

    def __getitem__(self, key: str):
        if key not in self._params:
            raise IndexError(f"config does not have field {key}")

        if key in self._values:
            return self._values[key]
        
        return self._params[key].default_value

    def __setitem__(self, key: str, val: int | float | str | bool):
        if key not in self._params:
            raise IndexError(f"config does not have field {key}")

        paramType = self._params[key]

        if not StrategyParamType.checkValIsExpected(paramType.param_type, val, switches=paramType.switches):
            raise ValueError(f"config expected for field {key} type {paramType.param_type.name} but got {type(val)} ({val})")

        self._values[key] = val


class Context:
    """
    Контекст определяет интерфейс, представляющий интерес для клиентов.
    """

    def __init__(self, strategy: Strategy) -> None:
        """
        Обычно Контекст принимает стратегию через конструктор, а также
        предоставляет сеттер для её изменения во время выполнения.
        """

        self._strategy = strategy

    @property
    def strategy(self) -> Strategy:
        """
        Контекст хранит ссылку на один из объектов Стратегии. Контекст не знает
        конкретного класса стратегии. Он должен работать со всеми стратегиями
        через интерфейс Стратегии.
        """
        return self._strategy

    @strategy.setter
    def strategy(self, strategy: Strategy) -> None:
        """
        Обычно Контекст позволяет заменить объект Стратегии во время выполнения.
        """
        self._strategy = strategy

    def do_some_clustering_image(self, pixels: np.ndarray, params: StrategyRunConfig, i) -> np.ndarray:
            """Выполняет кластеризацию изображения.

            Вместо того, чтобы самостоятельно реализовывать множественные версии
            алгоритма, Контекст делегирует некоторую работу объекту Стратегии.

            Аргументы:
                pixels (np.ndarray): Массив пикселей изображения.
                params StrategyRunConfig: Параметры для алгоритма кластеризации.
                i: Флаг, определяющий метод обработки.

            Возвращает:
                (np.ndarray) Метки кластеров для каждого пикселя.
            """
            if i > 0:
                # ОПТИМИЗАЦИЯ: Используем numpy для более эффективного преобразования
                # Преобразуем пиксели напрямую в массив без создания промежуточных списков
                if isinstance(pixels, np.ndarray):
                    X = pixels.reshape((-1, pixels.shape[-1])).astype(np.float64)
                else:
                    # Если это список, преобразуем в numpy массив
                    X = np.array(pixels, dtype=np.float64)
                    if X.ndim == 3:
                        X = X.reshape((-1, X.shape[-1]))
                
                # ------------------------------------------------------------------------------------- #
                labels = self._strategy.clastering_image(X, params)
                # ------------------------------------------------------------------------------------- #
                # Визуализация результата кластеризации (если нужна)
                # Примечание: Визуализация теперь выполняется в mainwindow.py
            else: 
                # None(used Rashape)
                # ОПТИМИЗАЦИЯ: Преобразуем в numpy массив только если нужно
                if isinstance(pixels, np.ndarray):
                    labels = self._strategy.clastering_image(pixels, params)
                else:
                    labels = self._strategy.clastering_image(pixels.tolist(), params)
            return labels

    def do_some_clustering_points(self, data, params: StrategyRunConfig) -> np.ndarray:
        """
        Выполняет кластеризацию точек.

        Аргументы:
            data: Входные данные в виде списка точек.
            params (StrategyRunConfig): Параметры для алгоритма кластеризации.

        Возвращает:
            (np.ndarray) Метки кластеров для каждой точки.
        """        
        fitchs = np.array(data, dtype=float)
        points = fitchs.transpose()
        if isinstance(self._strategy, ConcreteStrategyBIRCH_from_SKLEARN_LEARN):
            labels = self._strategy.clastering_points(points, params).tolist()
        else:
            labels = self._strategy.clastering_points(points, params)
        return labels


class StrategyParamType(Enum):
    Number = auto()
    UNumber = auto()
    Floating = auto()
    UFloating = auto()
    Switch = auto()
    Bool = auto()

    @staticmethod
    def checkValIsExpected(enumValue: StrategyParamType, value: int | float | bool | str, switches: List[str] = []) -> bool:
        match enumValue:
            case StrategyParamType.Number:
                return isinstance(value, int)
            case StrategyParamType.UNumber:
                return isinstance(value, int) and value >= 0
            case StrategyParamType.Floating:
                return isinstance(value, float)
            case StrategyParamType.UFloating:
                return isinstance(value, float) and value >= 0
            case StrategyParamType.Switch:
                return isinstance(value, str) and value in switches
            case StrategyParamType.Bool:
                return isinstance(value, bool)

        return False


class Strategy(ABC):
    """
    Интерфейс Стратегии объявляет операции, общие для всех поддерживаемых версий
    некоторого алгоритма.

    Контекст использует этот интерфейс для вызова алгоритма, определённого
    Конкретными Стратегиями.
    """

    @classmethod
    def params(cls):
        """Возвращает набор параметров метода кластеризации

        Возвращает:
            Dict[str, StrategyParam]: Набор параметров метода кластеризации
        """
        return cls._params

    @classmethod
    @abstractmethod
    def _setupParams(cls):
        """Инициализирует список параметров настроек стратегии

        Здесь наследники стратегии должны при помощи _addParam добавить все поддерживаемые стратегией опции.
        """
        pass

    @classmethod
    def _addParam(cls, id: str, name: str, param_type: StrategyParamType, descr: str, default_value: int | float | str | bool, switches: List[str] = list()):
        """Добавляет параметр настройки стратегии

        Аргументы:
            id (str): Идентификатор параметра, передаваемого объекта настройки стратегии (см. StrategyRunConfig)
            name (str): Человеко-читаемое имя параметра
            param_type (StrategyParamType): Тип значения параметра
            descr (str): Полное описание параметра
            default_value (int | float | str | bool): Значение по умолчанию. Если не задано, то будет использовано 0
                             для численных и первое значение из параметра с выбором из опций.
            switches (List[str], optional): Возможные значения параметра с типа "Выбор из нескольких". По умолчанию список пустой.

        Исключения:
            ValueError: Возникает при попытке установить возможный параметр типа StrategyParamType.Switch без единого возможного значения
        """

        if param_type == StrategyParamType.Switch:
            if len(switches) <= 0:
                raise ValueError("must be at least one switch")
            if default_value is None:
                default_value = switches[0]

        lowerId = id.lower().strip().replace(" ", "").replace("-", "_")

        if not hasattr(cls, "_params"):
            cls._params = dict()

        cls._params[lowerId] = StrategyParam(
            name, param_type, switches, re.sub('\\s{2,}', ' ', descr.strip()), default_value)

    @abstractmethod
    def clastering_image(self, pixels: np.ndarray, params: StrategyRunConfig) -> np.ndarray:
        pass

    @abstractmethod
    def clastering_points(self, points: np.ndarray, params: StrategyRunConfig) -> np.ndarray:
        pass

    def clusters_to_labels(self, clusters) -> List:
        """Метод преобразование cluster_index in labels для BIRCH из sklearn-learn.

        Аргументы:
            clusters (list): Список кластеров, где каждый кластер содержит индексы точек.
        
        Возвращает:
            (list) Список меток для каждой точки.
        """

        size = sum(map(lambda x: len(x), clusters))
        labels = [0] * size
        for cluster_index in range(len(clusters)):
            for i in clusters[cluster_index]:
                labels[i] = cluster_index

        return labels


@dataclass
class StrategyDescription:
    """Описание стратегии кластеризации
    """

    """Класс стратегии
    """
    strategyType: type 

    """Название стратегии
    """
    name: str

    """Краткое описание стратегии
    """
    description: str


class StrategiesManager:
    """Класс управления стратегиями

    Данный класс хранит в себе информацию об имеющихся стратегиях кластеризации. Для 
    регистрации новой стратегии необходимо воспользоваться декоратором registerStrategy.

    Имея информацию о стратегии, экземпляр данного класса может создать новый экземпляр
    стратегии кластеризации, и создать экземпляр настроек запуска необходимой стратегии
    кластеризации.
    """

    _strategies: Dict[str, StrategyDescription] = dict()

    @classmethod
    def strategies(cls):
        """Получить хранимые данные о стратегиях

        Возвращает:
            Dict[str, StrategyDescription]: Хранимые данные о стратегиях
        """
        return cls._strategies

    @classmethod
    def registerStrategy(cls, id: str, ui_name: str, description=""):
        """Декоратор для регистрации стратегии

        Аргументы:
            id (str): Идентификатор стратегии. При помощи него в дальнейшем можно
                      создать новый экземпляр стратегии
            ui_name (str): Человеко-читаемое название стратегии
            description (str, optional): Описание стратегии. По умолчанию не задано.

        Исключения:
            TypeError: Возникает при попытке добавить стратегию по уже занятому ID.
        """

        lowerId = id.lower().strip().replace(" ", "").replace("-", "_")

        def _innerDecor(strategyClass: type):
            if lowerId in cls._strategies:
                raise TypeError(
                    f"Id {lowerId} is already in use. Tried to register class named {strategyClass.__name__}")

            strategyClass._setupParams()
            cls._strategies[lowerId] = StrategyDescription(
                strategyClass, ui_name, description)
            return strategyClass
        return _innerDecor

    @classmethod
    def createStrategyById(cls, id: str) -> Strategy | None:
        """Создаёт экземпляр класса стратегии кластеризации по его идентификатору

        Аргументы:
            id (str): Идентификатор класса стратегии кластеризации

        Возвращает:
            Strategy | None: Возвращает экземпляр запрошенного класса, либо ничего, если по
                             данному идентификатору не было найдено информации о регистрации
        """
        if id in cls._strategies:
            return cls._strategies[id].strategyType()

        return None

    @classmethod
    def strategiesCount(cls) -> int:
        """Возвращает количество зарегистрированных стратегий

        Возвращает:
            int: Количество зарегистрированных стратегий
        """
        return len(cls._strategies)

    @classmethod
    def getStrategyRunConfigById(cls, id: str) -> StrategyRunConfig | None:
        if id in cls._strategies:
            return StrategyRunConfig(cls._strategies[id].strategyType.params())
        
        return None

