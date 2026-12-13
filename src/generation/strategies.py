"""Dataset generation strategies and shared coordinate transforms."""
from math import pi
import numpy as np
from sklearn.datasets import make_blobs, make_circles, make_moons
from src.generation.make_dna import make_dna
from src.generation.make_spheres import make_spheres
from src.core.generation_strategy_manager import (GenerationResult, GenerationStrategy,
    GenerationStrategyDescription, GenerationStrategyParam as Param, GenerationStrategiesManager)


def _transforms():
    return {f'{kind}_{axis}': Param(f'{"Масштаб" if kind == "scale" else "Смещение"} {axis.upper()}', float, default,
                                    description=f'Преобразование координаты {axis.upper()}.', min=-10.0, max=10.0, step=.01)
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
    return {'n_samples': Param('Количество точек (n)', int, 100, 'Количество создаваемых точек.', min=2, max=2000),
            'shuffle': Param('Перемешать', bool, True, 'Перемешивать порядок точек.'),
            'std': Param('Стандартное отклонение', float, 0.0, 'Отклонение гауссовского разброса.', min=0),
            'noise': Param('Шум', float, 0.0, 'Доля дополнительных случайных точек.', min=0, max=1, step=.01),
            'random_state': Param('Начальное значение', int, 0, 'Начальное значение генератора случайных чисел.', min=0)}


def _background(result, fraction, seed):
    if not 0 <= fraction <= 1:
        raise ValueError('Noise fraction must be between 0 and 1')
    count = round(len(result.points) * fraction)
    if not count:
        return result
    rng = np.random.default_rng(seed)
    low, high = result.points.min(axis=0), result.points.max(axis=0)
    points = np.concatenate((result.points, rng.uniform(low, high, (count, result.points.shape[1]))))
    labels = None if result.labels is None else np.concatenate((result.labels, np.full(count, -1)))
    return GenerationResult(points, labels, result.guides)


def _noise_args(args, *, gaussian=False):
    fraction = args.pop('noise', 0.0)
    if gaussian:
        args['noise'] = args.pop('std', 0.0)
    return fraction


@GenerationStrategiesManager.register('make_blobs')
class BlobsGenerationStrategy(GenerationStrategy):
    description = GenerationStrategyDescription('Blobs', 'Гауссовские кластеры в пространстве заданной размерности.')
    params = {'n_samples': Param('Количество точек (n)', int, 100, 'Количество создаваемых точек.', min=1, max=2000),
              'n_features': Param('Размерность (d)', int, 2, 'Количество признаков точки.', min=1),
              'centers': Param('Центры', int, 3, 'Количество центров кластеров.', min=1),
              'cluster_std': Param('Стандартное отклонение', float, 1.0, 'Разброс точек вокруг центров.', min=0),
              'noise': Param('Шум', float, 0.0, 'Доля дополнительных случайных точек.', min=0, max=1, step=.01),
              'shuffle': Param('Перемешать', bool, True, 'Перемешивать порядок точек.'),
              'random_state': Param('Начальное значение', int, 0, 'Начальное значение генератора случайных чисел.', min=0), **_transforms()}

    def generate(self, config):
        args, transforms = _split(config)
        fraction = _noise_args(args)
        return _background(_apply(GenerationResult(*make_blobs(**args)), transforms), fraction, args.get('random_state'))


@GenerationStrategiesManager.register('make_circles')
class CirclesGenerationStrategy(GenerationStrategy):
    description = GenerationStrategyDescription('Circles', 'Две концентрические окружности.', 2)
    params = {**_common(), 'factor': Param('Размер внутренней окружности', float, 0.8, 'Отношение радиусов окружностей.', min=0, max=0.999999), **_transforms()}

    def generate(self, config):
        args, transforms = _split(config)
        fraction = _noise_args(args, gaussian=True)
        return _background(_apply(GenerationResult(*make_circles(**args)), transforms), fraction, args.get('random_state'))


@GenerationStrategiesManager.register('make_moons')
class MoonsGenerationStrategy(GenerationStrategy):
    description = GenerationStrategyDescription('Moons', 'Две переплетённые полуокружности.', 2)
    params = {**_common(), **_transforms()}

    def generate(self, config):
        args, transforms = _split(config)
        fraction = _noise_args(args, gaussian=True)
        return _background(_apply(GenerationResult(*make_moons(**args)), transforms), fraction, args.get('random_state'))


@GenerationStrategiesManager.register('make_dna')
class DnaGenerationStrategy(GenerationStrategy):
    description = GenerationStrategyDescription('DNA', 'Две трёхмерные спирали с разбросом точек.', 3)
    params = {'n_samples': Param('Точек на спираль', int, 300, 'Количество точек на каждой спирали.', min=1, max=2000),
              'width': Param('Ширина', float, 0.5, 'Радиус спирали.', min=0),
              'std': Param('Стандартное отклонение', float, 0.05, 'Отклонение гауссовского разброса.', min=0),
              'noise': Param('Шум', float, 0.0, 'Доля дополнительных случайных точек.', min=0, max=1, step=.01),
              'random_state': Param('Начальное значение', int, 0, 'Начальное значение генератора случайных чисел.', min=0),
              'min_u': Param('Начальный угол', float, 0.0, 'Начальный угол спирали в радианах.'), 'max_u': Param('Конечный угол', float, 3 * pi, 'Конечный угол спирали в радианах.'), **_transforms()}

    def generate(self, config):
        args, transforms = _split(config)
        low, high = args.pop('center_low', 0.0), args.pop('center_high', 0.0)
        if low > high:
            raise ValueError('Minimum offset must not exceed maximum offset')
        fraction = _noise_args(args, gaussian=True)
        data, labels = make_dna(center_box=(low, high), **args)
        return _background(_apply(GenerationResult(np.asarray(data[0]).T, np.concatenate(labels),
                                      tuple(np.asarray(g).T for g in data[1:])), transforms), fraction, args.get('random_state'))


@GenerationStrategiesManager.register('make_spheres')
class SpheresGenerationStrategy(GenerationStrategy):
    description = GenerationStrategyDescription('Spheres', 'Две концентрические сферические поверхности.', 3)
    params = {**_common(), 'factor': Param('Размер внутренней сферы', float, 0.5, 'Отношение радиусов сфер.', min=0, max=0.999999), **_transforms()}

    def generate(self, config):
        args, transforms = _split(config)
        fraction = _noise_args(args, gaussian=True)
        data, labels = make_spheres(**args)
        return _background(_apply(GenerationResult(np.asarray(data).T, labels), transforms), fraction, args.get('random_state'))


def _distribution_params():
    return {'n_samples': Param('Количество точек (n)', int, 100, 'Количество создаваемых точек.', min=1, max=2000),
            'n_features': Param('Размерность (d)', int, 2, 'Количество признаков точки.', min=1),
            'noise': Param('Шум', float, 0.0, 'Доля дополнительных случайных точек.', min=0, max=1, step=.01),
            'random_state': Param('Начальное значение', int, 0, 'Начальное значение генератора случайных чисел.', min=0)}


class _Distribution(GenerationStrategy):
    def generate(self, config):
        args, transforms = _split(config)
        n_samples, n_features = args.pop('n_samples'), args.pop('n_features')
        seed = args.pop('random_state')
        fraction = _noise_args(args)
        if not isinstance(n_samples, int) or not isinstance(n_features, int) or n_samples < 1 or n_features < 1:
            raise ValueError('Samples and dimensions must be positive integers')
        points = getattr(np.random.default_rng(seed), self.method)(size=(n_samples, n_features), **args)
        return _background(_apply(GenerationResult(points), transforms), fraction, seed)


@GenerationStrategiesManager.register('normal')
class NormalGenerationStrategy(_Distribution):
    description = GenerationStrategyDescription('Normal', 'Нормальное распределение в пространстве заданной размерности.')
    method = 'normal'
    params = {**_distribution_params(), 'loc': Param('Среднее', float, 0.0, 'Среднее значение распределения.', min=-100),
              'scale': Param('Стандартное отклонение', float, 1.0, 'Стандартное отклонение распределения.', min=0), **_transforms()}


@GenerationStrategiesManager.register('exponential')
class ExponentialGenerationStrategy(_Distribution):
    description = GenerationStrategyDescription('Exponential', 'Экспоненциальное распределение в пространстве заданной размерности.')
    method = 'exponential'
    params = {**_distribution_params(), 'scale': Param('Масштаб', float, 1.0, 'Масштаб распределения.', min=0), **_transforms()}


@GenerationStrategiesManager.register('binomial')
class BinomialGenerationStrategy(_Distribution):
    description = GenerationStrategyDescription('Binomial', 'Биномиальное распределение в пространстве заданной размерности.')
    method = 'binomial'
    params = {**_distribution_params(), 'n': Param('Испытания', int, 10, 'Количество независимых испытаний.', min=0),
              'p': Param('Вероятность', float, 0.5, 'Вероятность успеха испытания.', min=0, max=1), **_transforms()}
