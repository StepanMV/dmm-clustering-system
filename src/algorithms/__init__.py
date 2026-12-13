"""Load clustering strategies into the canonical registry.

Optional implementations whose top-level dependency is missing are recorded in
``unavailable``. Errors inside an installed dependency or in our code propagate.
"""
import logging
from importlib import import_module

from src.core.algorithm_strategy_manager import AlgorithmStrategiesManager

_MODULES = (
    'agglomerative', 'ball_tree', 'bang', 'birch', 'clarans', 'clique',
    'cure', 'dbscan', 'denclue', 'fcm', 'fuzzy_cmeans', 'gaussian_mixture',
    'hdbscan', 'hp_stream', 'k_means', 'k_medians', 'mbsas', 'mean_shift',
    'mini_batch_k_means', 'optics', 'proclus', 'rock', 'som',
    'spectral_biclustering', 'spectral_clustering', 'vp_tree', 'wave',
    'x_means', 'robust_single_linkage',
)
_OPTIONAL = {'den_stream': 'denstream', 'pre_de_con': 'predecon'}
unavailable: dict[str, str] = {}

for _module in _MODULES:
    import_module(f'{__name__}.{_module}')

for _module, _dependency in _OPTIONAL.items():
    try:
        import_module(f'{__name__}.{_module}')
    except ModuleNotFoundError as _error:
        if _error.name != _dependency:
            raise
        unavailable[_module] = _dependency
        logging.getLogger('clustsystem.registry').warning(
            'Алгоритм %s недоступен: отсутствует зависимость %s', _module, _dependency)

__all__ = ['AlgorithmStrategiesManager', 'unavailable']
