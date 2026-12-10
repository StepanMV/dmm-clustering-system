"""Dataset generation strategies and shared coordinate transforms."""
from math import pi
import numpy as np
from sklearn.datasets import make_blobs, make_circles, make_moons
from src.generation.make_dna import make_dna
from src.generation.make_spheres import make_spheres
from src.util.generation_strategy_manager import (GenerationResult, GenerationStrategy,
    GenerationStrategyDescription, GenerationStrategyParam as Param, GenerationStrategiesManager)


def _transforms():
    return {f'{kind}_{axis}': Param(f'{kind.title()} {axis.upper()}', float, default,
                                    min=-10.0, max=10.0, step=.01)
            for axis in 'xyz' for kind, default in (('scale', 1.0), ('offset', 0.0))}


def _split(config):
    args = dict(config)
    transforms = {key: args.pop(key) for key in _transforms() if key in args}
    return args, transforms


def _apply(result, transforms):
    dimensions = result.points.shape[1]
    if dimensions > 3:
        return result
    scales = np.array([transforms.get(f'scale_{a}', 1.0) for a in 'xyz'[:dimensions]], dtype=float)
    offsets = np.array([transforms.get(f'offset_{a}', 0.0) for a in 'xyz'[:dimensions]], dtype=float)
    if not np.isfinite(scales).all() or not np.isfinite(offsets).all():
        raise ValueError('Scale and offset must be finite')
    return GenerationResult(result.points * scales + offsets, result.labels,
                            tuple(guide * scales + offsets for guide in result.guides))


def _common():
    return {'n_samples': Param('Samples', int, 100, min=2),
            'shuffle': Param('Shuffle', bool, True), 'noise': Param('Noise', float, 0.0, min=0),
            'random_state': Param('Random seed', int, 0, min=0)}


@GenerationStrategiesManager.register('make_blobs')
class BlobsGenerationStrategy(GenerationStrategy):
    description = GenerationStrategyDescription('Blobs', 'Gaussian clusters in configurable dimensions.')
    params = {'n_samples': Param('Samples', int, 100, min=1),
              'n_features': Param('Dimensions', int, 2, min=1),
              'centers': Param('Centers', int, 3, min=1),
              'cluster_std': Param('Cluster standard deviation', float, 1.0, min=0),
              'shuffle': Param('Shuffle', bool, True),
              'random_state': Param('Random seed', int, 0, min=0), **_transforms()}

    def generate(self, config):
        args, transforms = _split(config)
        return _apply(GenerationResult(*make_blobs(**args)), transforms)


@GenerationStrategiesManager.register('make_circles')
class CirclesGenerationStrategy(GenerationStrategy):
    description = GenerationStrategyDescription('Circles', 'Two concentric circles.', 2)
    params = {**_common(), 'factor': Param('Inner circle scale', float, 0.8, min=0, max=0.999999), **_transforms()}

    def generate(self, config):
        args, transforms = _split(config)
        return _apply(GenerationResult(*make_circles(**args)), transforms)


@GenerationStrategiesManager.register('make_moons')
class MoonsGenerationStrategy(GenerationStrategy):
    description = GenerationStrategyDescription('Moons', 'Two interleaving half circles.', 2)
    params = {**_common(), **_transforms()}

    def generate(self, config):
        args, transforms = _split(config)
        return _apply(GenerationResult(*make_moons(**args)), transforms)


@GenerationStrategiesManager.register('make_dna')
class DnaGenerationStrategy(GenerationStrategy):
    description = GenerationStrategyDescription('DNA', 'Two noisy three-dimensional helices.', 3)
    params = {'n_samples': Param('Samples per strand', int, 300, min=1),
              'width': Param('Width', float, 0.5, min=0),
              'noise': Param('Noise standard deviation', float, 0.05, min=0),
              'random_state': Param('Random seed', int, 0, min=0),
              'min_u': Param('Start angle', float, 0.0), 'max_u': Param('End angle', float, 3 * pi), **_transforms()}

    def generate(self, config):
        args, transforms = _split(config)
        low, high = args.pop('center_low', 0.0), args.pop('center_high', 0.0)
        if low > high:
            raise ValueError('Minimum offset must not exceed maximum offset')
        args.setdefault('noise', 0.0)
        data, labels = make_dna(center_box=(low, high), **args)
        return _apply(GenerationResult(np.asarray(data[0]).T, np.concatenate(labels),
                                      tuple(np.asarray(g).T for g in data[1:])), transforms)


@GenerationStrategiesManager.register('make_spheres')
class SpheresGenerationStrategy(GenerationStrategy):
    description = GenerationStrategyDescription('Spheres', 'Two concentric spheres.', 3)
    params = {**_common(), 'factor': Param('Inner sphere scale', float, 0.5, min=0, max=0.999999), **_transforms()}

    def generate(self, config):
        args, transforms = _split(config)
        data, labels = make_spheres(**args)
        return _apply(GenerationResult(np.asarray(data).T, labels), transforms)


def _distribution_params():
    return {'n_samples': Param('Samples', int, 100, min=1),
            'n_features': Param('Dimensions', int, 2, min=1),
            'random_state': Param('Random seed', int, 0, min=0)}


class _Distribution(GenerationStrategy):
    def generate(self, config):
        args, transforms = _split(config)
        n_samples, n_features = args.pop('n_samples'), args.pop('n_features')
        seed = args.pop('random_state')
        if not isinstance(n_samples, int) or not isinstance(n_features, int) or n_samples < 1 or n_features < 1:
            raise ValueError('Samples and dimensions must be positive integers')
        points = getattr(np.random.default_rng(seed), self.method)(size=(n_samples, n_features), **args)
        return _apply(GenerationResult(points), transforms)


@GenerationStrategiesManager.register('normal')
class NormalGenerationStrategy(_Distribution):
    description = GenerationStrategyDescription('Normal', 'N-dimensional normal distribution.')
    method = 'normal'
    params = {**_distribution_params(), 'loc': Param('Mean', float, 0.0, min=-100),
              'scale': Param('Standard deviation', float, 1.0, min=0), **_transforms()}


@GenerationStrategiesManager.register('exponential')
class ExponentialGenerationStrategy(_Distribution):
    description = GenerationStrategyDescription('Exponential', 'N-dimensional exponential distribution.')
    method = 'exponential'
    params = {**_distribution_params(), 'scale': Param('Distribution scale', float, 1.0, min=0), **_transforms()}


@GenerationStrategiesManager.register('binomial')
class BinomialGenerationStrategy(_Distribution):
    description = GenerationStrategyDescription('Binomial', 'N-dimensional binomial distribution.')
    method = 'binomial'
    params = {**_distribution_params(), 'n': Param('Trials', int, 10, min=0),
              'p': Param('Probability', float, 0.5, min=0, max=1), **_transforms()}
