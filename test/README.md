# Тесты алгоритмов кластеризации

Тесты используют тот же реестр, конфигурации и названия, что и интерфейс приложения.
Все команды выполняются из корня проекта.

## Проверка актуального API

```powershell
python -m unittest test.test_algorithm_api -v
```

Для каждого зарегистрированного алгоритма проверяются оба метода:

- `cluster_points(points, parameters)` — матрица `(число точек, число признаков)`;
- `cluster_image(pixels, parameters)` — RGB-строки `(число пикселей, 3)`;
- результат — одномерный целочисленный массив с одной меткой на входную строку.

Тесты также сверяют названия в таблице UI и визуализационных скриптах с
`AlgorithmStrategiesManager.get_description(strategy_id).name`, а выходные папки —
с ID из реестра. Недоступные необязательные зависимости дают явный `skip`, а не
успешный тест, который ничего не проверил.

## Визуализационные сценарии

Пример запуска без окон:

```powershell
python test/test_agglomerative.py --no-show
```

```powershell
python test/test_fcm.py --no-show
```

Без `--no-show` скрипт показывает графики после сохранения результатов.
Сценарии включают базовую 2D-кластеризацию, чувствительность к параметрам,
разные наборы данных, 3D и интеграцию через реестр. Некоторые алгоритмы имеют
дополнительные проверки шума, порядка точек или автоматического числа кластеров.

### Папки и названия

Папка определяется **ID алгоритма**, а не отображаемым названием или именем модуля:

```text
test/
  images/
    agglomerative_sk/
    dbscan_sk/
    fcm_pyc/
    kmedians_pyc/
    meanshift_sk/
    spectral_biclustering_sk/
    vptree_bregman/
    waveclustering/
    xmeans_pyc/
```

Общая формула: `Path(__file__).parent / "images" / STRATEGY_ID`.
Папка создаётся при сохранении графиков, не при импорте тестового модуля.
Обычные имена PNG: `test_basic_2d.png`, `test_parameters.png`,
`test_datasets.png`, `test_3d.png`, `test_strategy.png`.

`ALGORITHM_NAME` берётся из описания реестра: это то же имя, которое показывает UI.
Пользовательское имя сохранённой конфигурации может отличаться от имени алгоритма.

## Добавление нового сценария

Скопируйте `test_template.py` и задайте зарегистрированный `STRATEGY_ID`.
Используйте только публичный API:

```python
import src.algorithms  # Регистрация стратегий, включая проверку optional dependencies.
from src.core.algorithm_strategy_manager import AlgorithmStrategiesManager

STRATEGY_ID = 'agglomerative_sk'
ALGORITHM_NAME = AlgorithmStrategiesManager.get_description(STRATEGY_ID).name
parameters = AlgorithmStrategiesManager.create_config(STRATEGY_ID).parameters
parameters['n_clusters'] = 3
strategy = AlgorithmStrategiesManager.create(STRATEGY_ID)
labels = strategy.cluster_points(points, parameters)
```

Не транспонируйте матрицу точек: строки — объекты, столбцы — признаки.
Не используйте удалённые `Context`, `getStrategyRunConfigById`,
`clustering_points` или прежние имена классов `ConcreteStrategy*`.
Проверяйте параметры по `AlgorithmStrategiesManager.get_params(STRATEGY_ID)`.
Для Spectral Biclustering число кластеров столбцов не должно превышать число
признаков: для 2D-сценариев используйте допустимое `n_clusters`.

Не скрывайте реальные ошибки конструкцией `except Exception: pass` или простым
`return`: тест должен завершиться ошибкой, а отсутствие необязательной зависимости
должно быть явно обозначено через `unittest.SkipTest`.

## Регрессионные тесты

```powershell
python -m unittest test.test_denclue_fcm_regression test.test_proclus_regression test.test_robust_single_linkage -v
```

Полный набор тестов приложения:

```powershell
python -m unittest discover -s test
```

Для headless-запуска задайте `QT_QPA_PLATFORM=offscreen` и `MPLBACKEND=Agg`.

---

Исходная документация: Левинский Григорий Дмитриевич.
