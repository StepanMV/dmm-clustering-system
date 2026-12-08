"""Adapters around the existing dataset generation functions."""
from math import pi
import numpy as np
from sklearn.datasets import make_blobs, make_circles, make_moons
from src.generation.make_dna import make_dna
from src.generation.make_spheres import make_spheres
from src.util.generation_strategy_manager import (
    GenerationResult, GenerationStrategy, GenerationStrategyDescription,
    GenerationStrategyParam as Param, GenerationStrategiesManager,
)


def _common():
    return {
        'n_samples': Param('Samples', int, 100, min=2),
        'shuffle': Param('Shuffle', bool, True),
        'noise': Param('Noise', float, 0.0, min=0),
        'random_state': Param('Random seed', int, 0, min=0),
    }


@GenerationStrategiesManager.register('make_blobs')
class BlobsGenerationStrategy(GenerationStrategy):
    description = GenerationStrategyDescription('Blobs', 'Gaussian clusters in configurable dimensions.')
    params = {
        'n_samples': Param('Samples', int, 100, min=1),
        'n_features': Param('Dimensions', int, 2, min=1),
        'centers': Param('Centers', int, 3, min=1),
        'cluster_std': Param('Cluster standard deviation', float, 1.0, min=0),
        'shuffle': Param('Shuffle', bool, True),
        'random_state': Param('Random seed', int, 0, min=0),
    }

    def generate(self, config):
        return GenerationResult(*make_blobs(**config))


@GenerationStrategiesManager.register('make_circles')
class CirclesGenerationStrategy(GenerationStrategy):
    description = GenerationStrategyDescription('Circles', 'Two concentric circles.', 2)
    params = {**_common(), 'factor': Param('Inner circle scale', float, 0.8, min=0, max=0.999999)}

    def generate(self, config):
        return GenerationResult(*make_circles(**config))


@GenerationStrategiesManager.register('make_moons')
class MoonsGenerationStrategy(GenerationStrategy):
    description = GenerationStrategyDescription('Moons', 'Two interleaving half circles.', 2)
    params = _common()

    def generate(self, config):
        return GenerationResult(*make_moons(**config))


@GenerationStrategiesManager.register('make_dna')
class DnaGenerationStrategy(GenerationStrategy):
    description = GenerationStrategyDescription('DNA', 'Two noisy three-dimensional helices.', 3)
    params = {
        'n_samples': Param('Samples per strand', int, 300, min=1),
        'center_low': Param('Minimum offset', float, -1.0),
        'center_high': Param('Maximum offset', float, 1.0),
        'width': Param('Width', float, 0.5, min=0),
        'min_u': Param('Start angle', float, 0.0),
        'max_u': Param('End angle', float, 3 * pi),
    }

    def generate(self, config):
        args = dict(config)
        low, high = args.pop('center_low'), args.pop('center_high')
        if low > high:
            raise ValueError('Minimum offset must not exceed maximum offset')
        data, labels = make_dna(center_box=(low, high), **args)
        return GenerationResult(np.asarray(data[0]).T, np.concatenate(labels),
                                tuple(np.asarray(guide).T for guide in data[1:]))


@GenerationStrategiesManager.register('make_spheres')
class SpheresGenerationStrategy(GenerationStrategy):
    description = GenerationStrategyDescription('Spheres', 'Two concentric spheres.', 3)
    params = {**_common(), 'n_samples': Param('Samples', int, 100, min=50),
              'factor': Param('Inner sphere scale', float, 0.5, min=0, max=0.999999)}

    def generate(self, config):
        data, labels = make_spheres(**config)
        return GenerationResult(np.asarray(data).T, labels)
