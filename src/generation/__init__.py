"""Register dataset generators when the generation package is imported."""
from src.core.generation_strategy_manager import GenerationStrategiesManager
from . import strategies as _strategies

__all__ = ['GenerationStrategiesManager']
