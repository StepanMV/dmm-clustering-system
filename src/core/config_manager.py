from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any
from uuid import uuid4

from src.core.algorithm_strategy_manager import AlgorithmStrategyConfig
from src.core.generation_strategy_manager import GenerationStrategyConfig


@dataclass
class SavedConfig:
    kind: str
    definition_id: str
    name: str
    parameters: dict[str, Any]
    id: str = field(default_factory=lambda: str(uuid4()))
    enabled: bool = True

    def to_strategy(self) -> AlgorithmStrategyConfig:
        if self.kind != 'algorithm':
            raise ValueError('Это не конфигурация алгоритма')
        return AlgorithmStrategyConfig(self.definition_id, deepcopy(self.parameters), self.name)

    def to_generation(self) -> GenerationStrategyConfig:
        if self.kind != 'dataset':
            raise ValueError('Это не конфигурация набора данных')
        return GenerationStrategyConfig(self.definition_id, deepcopy(self.parameters), self.name)


def _encode(value):
    if isinstance(value, float):
        if math.isnan(value):
            raise ValueError('Нельзя сохранять NaN')
        if math.isinf(value):
            return {'$float': 'positive_infinity' if value > 0 else 'negative_infinity'}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, list):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise ValueError('Ключи словаря параметров должны быть строками')
        encoded = {key: _encode(item) for key, item in value.items()}
        if '$float' in value or '$dict' in value:
            return {'$dict': [[key, item] for key, item in encoded.items()]}
        return encoded
    raise ValueError(f'Неподдерживаемое значение параметра: {type(value).__name__}')


def _decode(value):
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if isinstance(value, dict):
        if '$float' in value:
            if set(value) != {'$float'} or value['$float'] not in ('positive_infinity', 'negative_infinity'):
                raise ValueError('Недопустимое представление бесконечности')
            return math.inf if value['$float'] == 'positive_infinity' else -math.inf
        if '$dict' in value:
            if set(value) != {'$dict'} or not isinstance(value['$dict'], list):
                raise ValueError('Недопустимое представление словаря')
            result = {}
            for pair in value['$dict']:
                if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str) or pair[0] in result:
                    raise ValueError('Недопустимый элемент словаря')
                result[pair[0]] = _decode(pair[1])
            return result
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Нестандартные числа JSON не поддерживаются')
    return value



def _migrate_generation(definition_id, parameters):
    if not isinstance(parameters, dict):
        return parameters
    if definition_id in ('make_circles', 'make_moons', 'make_spheres', 'make_dna'):
        if 'noise' in parameters and 'std' not in parameters:
            parameters['std'] = parameters.pop('noise')
        parameters.setdefault('noise', 0.0)
    elif definition_id == '__merged_dataset__':
        for member in parameters.get('members', []):
            if isinstance(member, dict):
                member['parameters'] = _migrate_generation(member.get('definition_id'), member.get('parameters', {}))
    return parameters

class ConfigManager:
    VERSION = 3

    def __init__(self):
        self._configs: dict[str, SavedConfig] = {}

    def list(self, kind: str | None = None) -> list[SavedConfig]:
        return deepcopy([c for c in self._configs.values() if kind is None or c.kind == kind])

    def enabled(self, kind: str | None = None) -> list[SavedConfig]:
        return [config for config in self.list(kind) if config.enabled]

    def get(self, config_id: str) -> SavedConfig:
        return deepcopy(self._configs[config_id])

    def add(self, config: SavedConfig) -> SavedConfig:
        self._validate(config)
        if config.id in self._configs:
            raise ValueError(f'Повторяющийся идентификатор конфигурации: {config.id}')
        self._configs[config.id] = deepcopy(config)
        return deepcopy(config)

    def update(self, config: SavedConfig) -> None:
        self._validate(config)
        if config.id not in self._configs:
            raise KeyError(config.id)
        self._configs[config.id] = deepcopy(config)

    def remove(self, config_id: str) -> None:
        del self._configs[config_id]

    def add_strategy(self, config: AlgorithmStrategyConfig) -> SavedConfig:
        return self.add(SavedConfig('algorithm', config.strategy_id, config.name, config.parameters))

    def add_generation(self, config: GenerationStrategyConfig) -> SavedConfig:
        return self.add(SavedConfig('dataset', config.strategy_id, config.name, config.parameters))

    def names(self, kind: str | None = None) -> set[str]:
        return {config.name for config in self.list(kind)}

    @staticmethod
    def _validate(config: SavedConfig) -> None:
        if not isinstance(config, SavedConfig):
            raise ValueError('Ожидается объект SavedConfig')
        for attribute in ('id', 'kind', 'definition_id', 'name'):
            value = getattr(config, attribute)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{attribute} должно быть непустой строкой')
        if type(config.enabled) is not bool:
            raise ValueError('Поле enabled должно иметь логическое значение')
        if not isinstance(config.parameters, dict):
            raise ValueError('Поле parameters должно быть словарём')
        _encode(config.parameters)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        records = []
        for config in self._configs.values():
            self._validate(config)
            records.append({'id': config.id, 'kind': config.kind, 'definition_id': config.definition_id,
                            'name': config.name, 'parameters': _encode(config.parameters), 'enabled': config.enabled})
        data = json.dumps({'version': self.VERSION, 'configs': records}, indent=2,
                          ensure_ascii=False, allow_nan=False) + '\n'
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                             prefix=f'.{path.name}.', suffix='.tmp', delete=False) as file:
                temp_path = Path(file.name)
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_path, path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    @classmethod
    def load(cls, path: str | Path) -> ConfigManager:
        with Path(path).open(encoding='utf-8') as file:
            data = json.load(file, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f'Invalid JSON number: {value}')))
        if not isinstance(data, dict) or set(data) != {'version', 'configs'}:
            raise ValueError('Недопустимый файл конфигурации')
        if type(data['version']) is not int or data['version'] not in (1, 2, cls.VERSION):
            raise ValueError(f"Неподдерживаемая версия конфигурации: {data['version']!r}")
        if not isinstance(data['configs'], list):
            raise ValueError('Поле configs должно быть списком')
        manager = cls()
        for record in data['configs']:
            keys = {'id', 'kind', 'definition_id', 'name', 'parameters'}
            if data['version'] >= 2:
                keys.add('enabled')
            if not isinstance(record, dict) or set(record) != keys:
                raise ValueError('Недопустимая запись конфигурации')
            parameters = _decode(record['parameters'])
            if data['version'] < 3 and record['kind'] == 'dataset':
                parameters = _migrate_generation(record['definition_id'], parameters)
            manager.add(SavedConfig(id=record['id'], kind=record['kind'], definition_id=record['definition_id'],
                                    name=record['name'], parameters=parameters,
                                    enabled=record.get('enabled', True)))
        return manager
