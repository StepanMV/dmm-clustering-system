"""
Тестовый скрипт для проверки PreDeCon с визуализацией
Автор: Тихонюк Д.А. [dimatihmkvkn123@outlook.com]

Запуск из корня проекта:
    python TestMethods/test_predecon.py --no-show
"""
import sys
from pathlib import Path
import matplotlib

if '--no-show' in sys.argv:
    matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from sklearn.datasets import make_blobs, make_moons, make_circles
from sklearn.metrics import adjusted_rand_score

# Добавляем корень проекта в путь
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
ALGORITHM_NAME = 'PreDeCon'
try:
    from src.algorithms.pre_de_con import ConcreteStrategyPreDeCon
    from src.algorithms import Context, AlgorithmStrategiesManager
    ALGORITHM_AVAILABLE = True
except ImportError as e:
    print(f'⚠️ Предупреждение: {e}')
    ALGORITHM_AVAILABLE = False
STRATEGY_AVAILABLE = ALGORITHM_AVAILABLE
TEST_DIR = Path(__file__).parent
IMAGES_DIR = TEST_DIR / "Images" / ALGORITHM_NAME
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
print('=' * 80)
print(f'📁 Директория для результатов: {IMAGES_DIR}')
print('=' * 80 + '\n')

# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ

def generate_test_data_2d(dataset_type='blobs', n_samples=500, **kwargs):
    '''Генерирует двумерные данные Blobs, Moons или Circles'''
    np.random.seed(kwargs.get('random_state', 42))
    if dataset_type == 'blobs':
        X, y_true = make_blobs(n_samples=n_samples, n_features=2, centers=kwargs.get('centers', 3),
            cluster_std=kwargs.get('cluster_std', 0.5), random_state=kwargs.get('random_state', 42))
    elif dataset_type == 'moons':
        X, y_true = make_moons(n_samples=n_samples, noise=kwargs.get('noise', 0.05),
            random_state=kwargs.get('random_state', 42))
    elif dataset_type == 'circles':
        X, y_true = make_circles(n_samples=n_samples, noise=kwargs.get('noise', 0.05),
            factor=kwargs.get('factor', 0.5), random_state=kwargs.get('random_state', 42))
    else:
        raise ValueError(f'Unknown dataset type: {dataset_type}')
    return X, y_true

def generate_test_data_3d(n_samples=500, n_clusters=3, cluster_std=0.5):
    '''Генерирует трехмерные данные Blobs'''
    X, y_true = make_blobs(n_samples=n_samples, n_features=3, centers=n_clusters,
        cluster_std=cluster_std, random_state=42)
    return X, y_true

def save_figure(fig, filename, dpi=150):
    '''Сохраняет график в папку результатов'''
    output_path = IMAGES_DIR / filename
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight')
    print(f"✅ Сохранено: {output_path.name}")

def count_clusters(labels):
    '''Подсчитывает количество кластеров (без учета шума)'''
    labels = np.asarray(labels)
    return len(np.unique(labels[labels != -1]))

def count_noise(labels):
    '''Подсчитывает количество шумовых точек'''
    labels = np.asarray(labels)
    return int(np.sum(labels == -1))

def run_predecon(X, eps=0.9, min_samples=5, max_dimensions=2, variance_thres=0.002,
    kappa=10.0, normalize=True, n_jobs=1):
    '''Запускает алгоритм с заданными параметрами'''
    X = np.asarray(X, dtype=np.float64)
    config = AlgorithmStrategiesManager.getStrategyRunConfigById('predecon')
    config['eps'] = eps
    config['min_samples'] = min_samples
    config['max_dimensions'] = max_dimensions
    config['variance_thres'] = variance_thres
    config['kappa'] = kappa
    config['n_jobs'] = n_jobs
    config['normalize'] = normalize
    # стандартизация и кластеризация выполняются внутри стратегии:
    strategy = ConcreteStrategyPreDeCon()
    labels = strategy.clustering_points(X, config)
    labels = np.asarray(labels, dtype=np.int32)
    assert labels.ndim == 1, 'Метки должны быть одномерным массивом!'
    assert len(labels) == len(X), 'Количество меток не совпадает с числом точек!'
    return labels

def print_stats(name, y_true, y_pred):
    '''Выводит статистику кластеризации и возвращает ее показатели'''
    n_clusters = count_clusters(y_pred)
    n_noise = count_noise(y_pred)
    ari = adjusted_rand_score(y_true, y_pred)
    print(f'Датасет: {name}')
    print(f'  Количество точек: {len(y_pred)}')
    print(f'  Найдено кластеров: {n_clusters}')
    print(f'  Шумовых точек: {n_noise}')
    print(f'  ARI: {ari:.4f}')
    return n_clusters, n_noise, ari

# ТЕСТ 1: БАЗОВАЯ 2D КЛАСТЕРИЗАЦИЯ

def test_basic_2d_clustering():
    '''Проверяет базовую двумерную кластеризацию'''
    print('=' * 80)
    print('ТЕСТ 1: Базовая 2D Кластеризация')
    print('=' * 80)
    if not ALGORITHM_AVAILABLE:
        print('❌ Алгоритм не доступен. Пропускаем тест')
        return
    X, y_true = generate_test_data_2d('blobs', n_samples=500, centers=3,
        cluster_std=0.5)
    y_pred = run_predecon(X, eps=0.9, min_samples=5, max_dimensions=2,
        variance_thres=0.002, kappa=10.0, normalize=True)
    n_clusters_pred, n_noise, ari = print_stats('Blobs (2D)', y_true, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    scatter1 = axes[0].scatter(X[:, 0], X[:, 1], c=y_true, cmap='viridis',
        alpha=0.6, s=30, edgecolors='k', linewidth=0.5)
    axes[0].set_title('Истинные Кластеры', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('X₁', fontsize=12)
    axes[0].set_ylabel('X₂', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    plt.colorbar(scatter1, ax=axes[0], label='Истинная метка')
    scatter2 = axes[1].scatter(X[:, 0], X[:, 1], c=y_pred, cmap='brg',
        alpha=0.6, s=30, edgecolors='k', linewidth=0.5)
    axes[1].set_title(f'{ALGORITHM_NAME} Результаты\n({n_clusters_pred} кластеров, {n_noise} шум)',
        fontsize=14, fontweight='bold')
    axes[1].set_xlabel('X₁', fontsize=12)
    axes[1].set_ylabel('X₂', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    plt.colorbar(scatter2, ax=axes[1], label='Предсказанная метка')
    plt.tight_layout()
    save_figure(fig, 'test_basic_2d.png')
    print()

# ТЕСТ 2: ЧУВСТВИТЕЛЬНОСТЬ К EPS

def test_parameter_sensitivity():
    '''Проверяет влияние параметра eps на кластеризацию'''
    print('=' * 80)
    print('ТЕСТ 2: Чувствительность к Параметру eps')
    print('=' * 80)
    if not ALGORITHM_AVAILABLE:
        print('❌ Алгоритм не доступен. Пропускаем тест')
        return
    X, y_true = generate_test_data_2d(
        "blobs",
        n_samples=500,
        centers=3,
        cluster_std=0.5,
    )
    eps_values = [0.5, 0.7, 0.9, 1.1]
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    axes = axes.ravel()
    for i, eps_val in enumerate(eps_values):
        y_pred = run_predecon(X, eps=eps_val, min_samples=5, max_dimensions=2,
            variance_thres=0.002, kappa=10.0, normalize=True)
        n_clusters, n_noise, ari = print_stats(f'eps={eps_val}', y_true, y_pred)
        axes[i].scatter(X[:, 0], X[:, 1], c=y_pred, cmap='brg',
            alpha=0.6, s=30, edgecolors='k', linewidth=0.5)
        axes[i].set_title(
            f'eps={eps_val}\n({n_clusters} кластеров, {n_noise} шум)\nARI={ari:.3f}',
            fontsize=12,
            fontweight='bold',
        )
        axes[i].set_xlabel('X₁')
        axes[i].set_ylabel('X₂')
        axes[i].grid(True, alpha=0.3)
    plt.tight_layout()
    save_figure(fig, 'test_parameters.png')
    print()

# ТЕСТ 3: РАЗНЫЕ ДАТАСЕТЫ

def test_different_datasets():
    '''Проверяет кластеризацию датасетов Blobs, Moons и Circles'''
    print('=' * 80)
    print('ТЕСТ 3: Разные Типы Датасетов')
    print('=' * 80)
    if not ALGORITHM_AVAILABLE:
        print('❌ Алгоритм не доступен. Пропускаем тест')
        return
    datasets = [
        ('Blobs (Сферические)', 'blobs', {'centers': 3, 'cluster_std': 0.5}),
        ('Moons (Полумесяцы)', 'moons', {'noise': 0.05}),
        ('Circles (Круги)', 'circles', {'noise': 0.05, 'factor': 0.5}),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, (name, dataset_type, params) in enumerate(datasets):
        X, y_true = generate_test_data_2d(dataset_type, n_samples=500, **params)
        # Можно слегка варьировать параметры под тип данных
        if dataset_type == 'blobs':
            y_pred = run_predecon(X, eps=0.9, min_samples=5, max_dimensions=2, variance_thres=0.002,
                kappa=10.0, normalize=True)
        elif dataset_type == 'moons':
            y_pred = run_predecon(X, eps=0.35, min_samples=5, max_dimensions=2, variance_thres=0.01,
                kappa=10.0, normalize=True)
        else:  # circles
            y_pred = run_predecon(X, eps=0.30, min_samples=5, max_dimensions=2, variance_thres=0.01,
                kappa=10.0, normalize=True)
        n_clusters, n_noise, ari = print_stats(name, y_true, y_pred)
        axes[i].scatter(X[:, 0], X[:, 1], c=y_pred, cmap='brg', alpha=0.6, s=30,
            edgecolors='k', linewidth=0.5)
        axes[i].set_title(f'{name}\n({n_clusters} кластеров, {n_noise} шум)',
            fontsize=12, fontweight='bold')
        axes[i].set_xlabel('X₁')
        axes[i].set_ylabel('X₂')
        axes[i].grid(True, alpha=0.3)
        print(f'  {name}: ARI={ari:.4f}')
    plt.tight_layout()
    save_figure(fig, 'test_datasets.png')
    print()
    
# ТЕСТ 4: 3D КЛАСТЕРИЗАЦИЯ

def test_3d_clustering():
    '''Проверяет 3-хмерную кластеризацию и ее визуализацию'''
    print('=' * 80)
    print('ТЕСТ 4: 3D Кластеризация')
    print('=' * 80)
    if not ALGORITHM_AVAILABLE:
        print('❌ Алгоритм не доступен. Пропускаем тест')
        return
    X, y_true = generate_test_data_3d(n_samples=500, n_clusters=3, cluster_std=0.5)
    y_pred = run_predecon(X, eps=1.0, min_samples=5, max_dimensions=3, variance_thres=0.01,
        kappa=10.0, normalize=True)
    n_clusters, n_noise, ari = print_stats('3D Blobs', y_true, y_pred)
    fig = plt.figure(figsize=(16, 6))
    ax1 = fig.add_subplot(1, 3, 1, projection='3d')
    scatter1 = ax1.scatter(X[:, 0], X[:, 1], X[:, 2], c=y_true, cmap='viridis',
        alpha=0.6, s=30, edgecolors='k', linewidth=0.5)
    ax1.set_title('3D: Истинные Кластеры', fontsize=12, fontweight='bold')
    ax1.set_xlabel('X₁')
    ax1.set_ylabel('X₂')
    ax1.set_zlabel('X₃')
    plt.colorbar(scatter1, ax=ax1, shrink=0.5)
    ax2 = fig.add_subplot(1, 3, 2, projection='3d')
    scatter2 = ax2.scatter(X[:, 0], X[:, 1], X[:, 2], c=y_pred, cmap='brg',
        alpha=0.6, s=30, edgecolors='k', linewidth=0.5)
    ax2.set_title(f'3D: {ALGORITHM_NAME}\n({n_clusters} кластеров)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('X₁')
    ax2.set_ylabel('X₂')
    ax2.set_zlabel('X₃')
    plt.colorbar(scatter2, ax=ax2, shrink=0.5)
    ax3 = fig.add_subplot(1, 3, 3)
    scatter3 = ax3.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='brg', alpha=0.6, s=30, edgecolors='k', linewidth=0.5)
    ax3.set_title('2D Проекция (XY)', fontsize=12, fontweight='bold')
    ax3.set_xlabel('X₁')
    ax3.set_ylabel('X₂')
    ax3.grid(True, alpha=0.3)
    plt.colorbar(scatter3, ax=ax3)
    plt.tight_layout()
    save_figure(fig, 'test_3d.png')
    print()

# ТЕСТ 5: ИНТЕГРАЦИЯ СО STRATEGY PATTERN

def test_strategy_integration():
    '''Проверяет интеграцию PreDeCon через AlgorithmStrategy и Context'''
    print('=' * 80)
    print('ТЕСТ 5: Интеграция с Фреймворком (AlgorithmStrategy Pattern)')
    print('=' * 80)
    if not STRATEGY_AVAILABLE:
        print('❌ AlgorithmStrategy Pattern не доступен. Пропускаем тест')
        return
    X, y_true = generate_test_data_2d('blobs', n_samples=500, centers=2, cluster_std=0.5)
    try:
        config = AlgorithmStrategiesManager.getStrategyRunConfigById('predecon')
        config['eps'] = 0.9
        config['min_samples'] = 5
        config['max_dimensions'] = 2
        config['variance_thres'] = 0.002
        config['kappa'] = 10.0
        config['n_jobs'] = 1
        config['normalize'] = True
        strategy = ConcreteStrategyPreDeCon()
        context = Context(strategy)
        # Context в проекте ожидает точки в транспонированном виде
        y_pred = context.do_some_clustering_points(X.T, config)
        n_clusters = len(np.unique(y_pred[y_pred != -1]))
        n_noise = np.sum(np.asarray(y_pred) == -1)
        ari = adjusted_rand_score(y_true, y_pred)
        print(f'Количество точек: {len(X)}')
        print(f'Найдено кластеров: {n_clusters}')
        print(f'Шумовых точек: {n_noise}')
        print(f'ARI: {ari:.4f}')
        fig, ax = plt.subplots(1, 1, figsize=(10, 7))
        scatter = ax.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='brg', alpha=0.6,
            s=30, edgecolors='k', linewidth=0.5)
        ax.set_title(f'{ALGORITHM_NAME} через AlgorithmStrategy Pattern\n({n_clusters} кластеров)', fontsize=14, fontweight='bold')
        ax.set_xlabel('X₁', fontsize=12)
        ax.set_ylabel('X₂', fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax, label='Кластер')
        plt.tight_layout()
        save_figure(fig, 'test_strategy.png')
        print()
    except Exception as e:
        print(f'❌ Ошибка при интеграционном тесте: {e}')
        raise

# ТЕСТ 6: ПРОВЕРКА КОРРЕКТИРОВОК

def test_predecon_fixes():
    '''Проверяет корректность внесённых исправлений'''
    print('=' * 80)
    print('ТЕСТ 6: Проверка корректировок PreDeCon')
    print('=' * 80)
    # Проверка учёта самой точки в её окрестности
    X = np.array([
        [0.00],
        [0.01],
        [0.02],
        [0.03],
        [0.04]
    ])
    labels = run_predecon(X, eps=0.5, min_samples=5, max_dimensions=1, variance_thres=0.01,
        kappa=10.0, normalize=False)
    assert count_clusters(labels) == 1, 'Ожидался один кластер!'
    assert count_noise(labels) == 0, 'Шумовых точек быть не должно!'
    print('✅ Учёт самой точки в окрестности: OK')
    # Проверка нулевого порога локальной дисперсии
    X = np.array([
        [0.0],
        [0.0],
        [10.0]
    ])
    labels = run_predecon(X, eps=0.5, min_samples=2, max_dimensions=1, variance_thres=0.0,
        kappa=10.0, normalize=False)
    assert np.array_equal(labels, [0, 0, -1]), \
        'Некорректная кластеризация при delta=0!'
    print('✅ Нулевой порог локальной дисперсии: OK')
    print()

# MAIN

def main():
    '''Запускает все стандартные тесты и управляет отображением графиков'''
    print('=' * 80)
    print(f'ТЕСТИРОВАНИЕ {ALGORITHM_NAME}')
    print('=' * 80)
    if not ALGORITHM_AVAILABLE:
        print('❌ ОШИБКА: Алгоритм не доступен!')
        return
    test_basic_2d_clustering()
    test_parameter_sensitivity()
    test_different_datasets()
    test_3d_clustering()
    test_strategy_integration()
    test_predecon_fixes()
    print('=' * 80)
    print('✅ Все тесты завершены')
    print(f'📁 Графики сохранены в: {IMAGES_DIR}')
    print('=' * 80)
    if '--no-show' not in sys.argv:
        plt.show()
    else:
        plt.close('all')
if __name__ == '__main__':
    main()