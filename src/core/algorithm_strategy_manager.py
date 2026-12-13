import logging
from src.core.app_logging import log_buffer  # Install before registration.
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, ClassVar
import numpy as np

# conceptual params (e.g. N is an int with values in [0, 10])
@dataclass
class AlgorithmStrategyParam:
    name: str
    value_type: type
    default: Any

    description: str = ""

    min: float | None = None
    max: float | None = None
    step: float | None = None

    choices: list[Any] = field(default_factory=list)

@dataclass
class AlgorithmStrategyFeatures:
    category: str | None # Hierarchical Density Grid Model Partitioning
    publication_year: int | None
    large_dataset: bool | None
    high_dimensional: bool | None
    stream_data: bool | None
    spatial_data: bool | None
    handling_noise: bool | None
    arbitrary_shape: bool | None
    sequence_independent: bool | None
    scalability: str | None # Low Middle High
    parameters: int | None
    time_complexity: str | None
    time_complexity_class: str | None # Low Middle High
    data_type: str | None # Discrete Numerical Mixed

@dataclass
class AlgorithmStrategyDescription:
    name: str
    text_description: str
    features: AlgorithmStrategyFeatures

# implemented params (e.g. N = 5)
@dataclass
class AlgorithmStrategyConfig:
    strategy_id: str
    parameters: dict[str, Any]
    name: str = ""


class AlgorithmStrategy(ABC):
    params: ClassVar[dict[str, AlgorithmStrategyParam]] = {}
    description: ClassVar[AlgorithmStrategyDescription]

    @abstractmethod
    def cluster_points(self, points: np.ndarray, config: dict) -> np.ndarray:
        pass

    @abstractmethod
    def cluster_image(self, pixels: np.ndarray, config: dict) -> np.ndarray:
        pass


class AlgorithmStrategiesManager:
    _strategies: ClassVar[dict[str, type[AlgorithmStrategy]]] = {}

    @classmethod
    def register(cls, id: str):
        def decorator(strategy_class):
            if id in cls._strategies:
                raise ValueError(f"AlgorithmStrategy '{id}' already registered")

            cls._strategies[id] = strategy_class
            logging.getLogger('clustsystem.registry').info('Зарегистрирован алгоритм: %s', id)
            return strategy_class

        return decorator

    @classmethod
    def create(cls, id: str) -> AlgorithmStrategy:
        return cls._strategies[id]()

    @classmethod
    def create_config(cls, id: str) -> AlgorithmStrategyConfig:
        return AlgorithmStrategyConfig(
            strategy_id=id,
            parameters={key: deepcopy(param.default) for key, param in cls.get_params(id).items()}
        )

    @classmethod
    def get_params(cls, id: str) -> dict[str, AlgorithmStrategyParam]:
        return cls._strategies[id].params

    @classmethod
    def get_description(cls, id: str) -> AlgorithmStrategyDescription:
        return cls._strategies[id].description

    @classmethod
    def available(cls) -> dict[str, type[AlgorithmStrategy]]:
        return cls._strategies


