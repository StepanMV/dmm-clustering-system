"""Characteristics from the user-supplied comparison tables.

Parameter counts are literature characteristics, not UI option counts. The
separate scalable-method flag is not represented by AlgorithmStrategyFeatures.
"""
from src.util.algorithm_strategy_manager import AlgorithmStrategyFeatures

_ROWS = {
    'birch_sk': ('Hierarchical', 1996, 'High', 2, 'O(n)', 'Low', 'Numerical'),
    'birch_pyc': ('Hierarchical', 1996, 'High', 2, 'O(n)', 'Low', 'Numerical'),
    'cure': ('Hierarchical', 1998, 'High', 2, 'O(n² log n)', 'High', 'Numerical'),
    'rock': ('Hierarchical', 2000, 'Middle', 2, 'O(n² log n)', 'High', 'Discrete'),
    'spectral_clustering_sk': ('Hierarchical', 2002, 'Low', 1, 'O(n)', 'Low', 'Numerical'),
    'dbscan_sk': ('Density', 1996, 'Middle', 2, 'O(n log n)', 'Middle', 'Numerical'),
    'denclue': ('Density', 1998, 'Middle', 1, 'O(n²)', 'High', 'Numerical'),
    'optics_sk': ('Density', 1999, 'Middle', 2, 'O(n²)', 'High', 'Numerical'),
    'meanshift_sk': ('Density', 2002, 'Low', 2, '(kernel)', 'High', 'Discrete'),
    'predecon': ('Density', 2004, 'Low', 4, 'O(d n²)', 'High', 'Numerical'),
    'denstream': ('Density', 2006, 'High', 4, 'O(n)', 'Low', 'Numerical'),
    'bang': ('Grid', 1997, 'Low', 2, 'O(n)', 'Low', 'Numerical'),
    'proclus': ('Grid', 1997, 'Low', 2, 'O(n)', 'Low', 'Mixed'),
    'clique': ('Grid', 1998, 'High', 2, 'O(n + k²)', 'Low', 'Numerical'),
    'fcm_pyc': ('Model', 1984, 'Middle', 1, 'O(n)', 'Low', 'Numerical'),
    'fuzzy_cmeans': ('Model', 1984, 'Middle', 1, 'O(n)', 'Low', 'Numerical'),
    'som_pyc': ('Model', 1999, 'Low', 3, 'O(n² m)', 'High', 'Numerical'),
    'gaussian_mixture_sk': ('Model', 2000, 'Low', 0, 'O(k t n²)', 'High', 'Numerical'),
    'kmeans_sk': ('Partitioning', 1967, 'High', 2, 'O(n k d t)', 'Middle', 'Numerical'),
    'clarans': ('Partitioning', 2002, 'Middle', 2, 'O(n² k)', 'High', 'Numerical'),
    'hpstream': ('Partitioning', 2004, 'High', 0, 'O(n)', 'Low', 'Numerical'),
}


def strategy_features(strategy_id: str) -> AlgorithmStrategyFeatures:
    """Create independent metadata; fields not transcribed remain unknown."""
    category, year, scalability, parameters, complexity, complexity_class, data_type = _ROWS.get(strategy_id, (None,) * 7)
    return AlgorithmStrategyFeatures(
        category=category, publication_year=year, large_dataset=None,
        high_dimensional=None, stream_data=None, spatial_data=None,
        handling_noise=None, arbitrary_shape=None, sequence_independent=None,
        scalability=scalability, parameters=parameters, time_complexity=complexity,
        time_complexity_class=complexity_class, data_type=data_type,
    )
