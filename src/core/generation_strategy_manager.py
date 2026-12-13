"""Generation contracts. Results use a samples-by-features point array."""
import logging
from src.core.app_logging import log_buffer  # Install before registration.
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, ClassVar
import numpy as np


@dataclass
class GenerationStrategyParam:
    name: str
    value_type: type
    default: Any
    description: str = ''
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list[Any] = field(default_factory=list)


@dataclass
class GenerationStrategyDescription:
    name: str
    text_description: str
    dimensions: int | None = None


@dataclass
class GenerationStrategyConfig:
    strategy_id: str
    parameters: dict[str, Any]
    name: str = ''


@dataclass
class GenerationResult:
    """Generated points, optional ground-truth labels and optional guides."""
    points: np.ndarray
    labels: np.ndarray | None = None
    guides: tuple[np.ndarray, ...] = ()

    def __post_init__(self):
        self.points = np.asarray(self.points)
        if self.points.ndim != 2:
            raise ValueError('points must have shape (samples, features)')
        if self.labels is not None:
            self.labels = np.asarray(self.labels)
            if self.labels.ndim != 1 or len(self.labels) != len(self.points):
                raise ValueError('labels must have one entry per sample')
        self.guides = tuple(np.asarray(guide) for guide in self.guides)
        if any(guide.ndim != 2 or guide.shape[1] != self.points.shape[1] for guide in self.guides):
            raise ValueError('guides must have the same feature count as points')


class GenerationStrategy(ABC):
    params: ClassVar[dict[str, GenerationStrategyParam]] = {}
    description: ClassVar[GenerationStrategyDescription]

    @abstractmethod
    def generate(self, config: dict[str, Any]) -> GenerationResult:
        """Generate a dataset from a parameter dictionary."""


class GenerationStrategiesManager:
    _strategies: ClassVar[dict[str, type[GenerationStrategy]]] = {}

    @classmethod
    def register(cls, id: str):
        def decorator(strategy_class):
            if id in cls._strategies:
                raise ValueError(f"Generation strategy '{id}' already registered")
            cls._strategies[id] = strategy_class
            logging.getLogger('clustsystem.registry').info('Registered generator: %s', id)
            return strategy_class
        return decorator

    @classmethod
    def create(cls, id: str) -> GenerationStrategy:
        if id == MERGED_DATASET_ID:
            return _MergedGenerationStrategy()
        return cls._strategies[id]()

    @classmethod
    def create_config(cls, id: str) -> GenerationStrategyConfig:
        return GenerationStrategyConfig(id, {key: deepcopy(param.default)
                                            for key, param in cls.get_params(id).items()})

    @classmethod
    def get_params(cls, id: str) -> dict[str, GenerationStrategyParam]:
        return cls._strategies[id].params

    @classmethod
    def get_description(cls, id: str) -> GenerationStrategyDescription:
        return cls._strategies[id].description

    @classmethod
    def available(cls) -> dict[str, type[GenerationStrategy]]:
        return dict(cls._strategies)


MERGED_DATASET_ID = '__merged_dataset__'


def generate_merged_dataset(parameters, *, sample_limit=None):
    """Generate members with non-overlapping labels and matching feature counts."""
    members = parameters.get('members')
    if not isinstance(members, list) or len(members) < 2:
        raise ValueError('A merged dataset requires at least two members')
    points, labels, guides, guide_labels = [], [], [], []
    next_label = 0
    dimensions = None
    for member in members:
        if not isinstance(member, dict) or member.get('definition_id') not in GenerationStrategiesManager.available():
            raise ValueError('A merged dataset generator is unavailable')
        args = deepcopy(member.get('parameters', {}))
        if sample_limit is not None and args.get('n_samples', 0) > sample_limit:
            args['n_samples'] = sample_limit
        result = GenerationStrategiesManager.create(member['definition_id']).generate(args)
        if dimensions is None:
            dimensions = result.points.shape[1]
        if result.points.shape[1] != dimensions:
            raise ValueError('Datasets must have the same number of dimensions')
        if result.labels is None:
            local = np.zeros(len(result.points), dtype=int)
            count = 1
        else:
            local = np.full(len(result.labels), -1, dtype=int)
            unique = np.unique(result.labels[result.labels != -1])
            for index, label in enumerate(unique):
                local[result.labels == label] = index
            count = len(unique)
        points.append(result.points)
        labels.append(np.where(local == -1, -1, local + next_label))
        for index, guide in enumerate(result.guides):
            guides.append(guide)
            guide_labels.append(next_label + min(index, max(count - 1, 0)))
        next_label += count
    result = GenerationResult(np.concatenate(points), np.concatenate(labels), tuple(guides))
    result.guide_labels = tuple(guide_labels)
    return result


class _MergedGenerationStrategy(GenerationStrategy):
    def generate(self, config):
        return generate_merged_dataset(config)
