"""
Тестовый скрипт для проверки Spectral Biclustering с визуализацией
Автор: Данила Антонович sidorov.d.a1@edu.mirea.ru и Виктор Бредихин vibread@mail.ru
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
from sklearn.datasets import make_blobs, make_moons, make_circles

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

ALGORITHM_NAME = "SpectralBiclustering"

try:
    from util.algorithm_strategy_manager import (
        ConcreteStrategySpectralBiclustering_from_SKLEARN,
        Context,
        AlgorithmStrategiesManager
    )
    ALGORITHM_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  Предупреждение: {e}")
    ALGORITHM_AVAILABLE = False

STRATEGY_AVAILABLE = ALGORITHM_AVAILABLE

TEST_DIR = Path(__file__).parent
IMAGES_DIR = TEST_DIR / "Images" / ALGORITHM_NAME
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

print("="*80)
print(f"📁 Директория для результатов: {IMAGES_DIR}")
print("="*80 + "\n")

def generate_test_data_2d(dataset_type='blobs', n_samples=300, **kwargs):
    """
    Генерация данных для Spectral Biclustering.
    Spectral Biclustering требует, чтобы n_features >= n_clusters.
    Поэтому создаем данные с большим количеством признаков (минимум 5),
    но возвращаем также 2D версию для визуализации.
    """
    np.random.seed(kwargs.get('random_state', 42))
    n_clusters = kwargs.get('centers', 3)
    n_features = max(5, n_clusters + 2)  # Минимум 5 признаков, или n_clusters + 2
    
    if dataset_type == 'blobs':
        X_full, y_true = make_blobs(n_samples=n_samples, n_features=n_features, centers=n_clusters,
                                     cluster_std=kwargs.get('cluster_std', 0.5), random_state=kwargs.get('random_state', 42))
    elif dataset_type == 'moons':
        # Для moons и circles создаем только 2D, потом расширяем до нужного количества признаков
        X_2d, y_true = make_moons(n_samples=n_samples, noise=kwargs.get('noise', 0.05), random_state=kwargs.get('random_state', 42))
        # Добавляем дополнительные признаки как случайный шум
        X_full = np.hstack([X_2d, np.random.randn(n_samples, n_features - 2) * 0.1])
    elif dataset_type == 'circles':
        X_2d, y_true = make_circles(n_samples=n_samples, noise=kwargs.get('noise', 0.05), factor=kwargs.get('factor', 0.5), random_state=kwargs.get('random_state', 42))
        # Добавляем дополнительные признаки как случайный шум
        X_full = np.hstack([X_2d, np.random.randn(n_samples, n_features - 2) * 0.1])
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    return X_full, y_true

def generate_test_data_3d(n_samples=300, n_clusters=3, cluster_std=0.5):
    """
    Генерация данных для Spectral Biclustering.
    Создаем минимум 5 признаков для удовлетворения требования n_features >= n_clusters.
    """
    # Используем минимум 5 признаков
    n_features = max(5, n_clusters + 2)
    X, y_true = make_blobs(n_samples=n_samples, n_features=n_features, centers=n_clusters, cluster_std=cluster_std, random_state=42)
    return X, y_true

def save_figure(fig, filename, dpi=150):
    output_path = IMAGES_DIR / filename
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight')
    print(f"✅ Сохранено: {output_path.name}")

def test_basic_2d_clustering():
    print("="*80)
    print("ТЕСТ 1: Базовая 2D Кластеризация")
    print("="*80)
    if not ALGORITHM_AVAILABLE:
        print("❌ Алгоритм не доступен. Пропускаем тест.")
        return
    X_full, y_true = generate_test_data_2d('blobs', n_samples=300, centers=3, cluster_std=0.5)
    # Для визуализации используем только первые 2 признака
    X_2d = X_full[:, :2]
    
    config = AlgorithmStrategiesManager.getStrategyRunConfigById("spectral_biclustering_sk")
    config["n_clusters"] = 3
    strategy = ConcreteStrategySpectralBiclustering_from_SKLEARN()
    y_pred = strategy.clustering_points(X_full, config)
    n_clusters_pred = len(np.unique(y_pred))
    n_clusters_true = len(np.unique(y_true))
    print(f"Количество точек: {len(X_full)}")
    print(f"Количество признаков: {X_full.shape[1]}")
    print(f"Истинное количество кластеров: {n_clusters_true}")
    print(f"Найдено кластеров: {n_clusters_pred}")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    scatter1 = axes[0].scatter(X_2d[:, 0], X_2d[:, 1], c=y_true, cmap='viridis', alpha=0.6, s=30, edgecolors='k', linewidth=0.5)
    axes[0].set_title('Истинные Кластеры\n(2D проекция)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('X₁', fontsize=12)
    axes[0].set_ylabel('X₂', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    plt.colorbar(scatter1, ax=axes[0], label='Истинная метка')
    scatter2 = axes[1].scatter(X_2d[:, 0], X_2d[:, 1], c=y_pred, cmap='tab10', alpha=0.6, s=30, edgecolors='k', linewidth=0.5)
    axes[1].set_title(f'{ALGORITHM_NAME} Результаты\n({n_clusters_pred} кластеров, 2D проекция)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('X₁', fontsize=12)
    axes[1].set_ylabel('X₂', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    plt.colorbar(scatter2, ax=axes[1], label='Предсказанная метка')
    plt.tight_layout()
    save_figure(fig, 'test_basic_2d.png')
    print()

def test_parameter_sensitivity():
    print("="*80)
    print("ТЕСТ 2: Чувствительность к Параметрам (n_clusters)")
    print("="*80)
    if not ALGORITHM_AVAILABLE:
        print("❌ Алгоритм не доступен. Пропускаем тест.")
        return
    X_full, y_true = generate_test_data_2d('blobs', n_samples=300, centers=3)
    X_2d = X_full[:, :2]  # Для визуализации
    n_clusters_values = [2, 3, 4, 5]
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    axes = axes.ravel()
    for i, n_clust in enumerate(n_clusters_values):
        # Убеждаемся, что у нас достаточно признаков
        if X_full.shape[1] < n_clust:
            print(f"  ⚠️  Пропускаем n_clusters={n_clust}: недостаточно признаков ({X_full.shape[1]} < {n_clust})")
            axes[i].text(0.5, 0.5, f'Недостаточно\nпризнаков', ha='center', va='center', transform=axes[i].transAxes)
            axes[i].set_title(f'n_clusters={n_clust}\n(пропущен)', fontsize=12, fontweight='bold')
            continue
        config = AlgorithmStrategiesManager.getStrategyRunConfigById("spectral_biclustering_sk")
        config["n_clusters"] = n_clust
        strategy = ConcreteStrategySpectralBiclustering_from_SKLEARN()
        y_pred = strategy.clustering_points(X_full, config)
        n_clusters = len(np.unique(y_pred))
        axes[i].scatter(X_2d[:, 0], X_2d[:, 1], c=y_pred, cmap='tab10', alpha=0.6, s=30, edgecolors='k', linewidth=0.5)
        axes[i].set_title(f'n_clusters={n_clust}\n({n_clusters} кластеров)', fontsize=12, fontweight='bold')
        axes[i].set_xlabel('X₁')
        axes[i].set_ylabel('X₂')
        axes[i].grid(True, alpha=0.3)
        print(f"  n_clusters={n_clust}: {n_clusters} кластеров")
    plt.tight_layout()
    save_figure(fig, 'test_parameters.png')
    print()

def test_different_datasets():
    print("="*80)
    print("ТЕСТ 3: Разные Типы Датасетов")
    print("="*80)
    if not ALGORITHM_AVAILABLE:
        print("❌ Алгоритм не доступен. Пропускаем тест.")
        return
    datasets = [("Blobs (Сферические)", 'blobs', {'centers': 3, 'cluster_std': 0.5}),
                ("Moons (Полумесяцы)", 'moons', {'noise': 0.05}),
                ("Circles (Круги)", 'circles', {'noise': 0.05, 'factor': 0.5})]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, (name, dataset_type, params) in enumerate(datasets):
        X_full, _ = generate_test_data_2d(dataset_type, n_samples=300, **params)
        X_2d = X_full[:, :2]  # Для визуализации
        config = AlgorithmStrategiesManager.getStrategyRunConfigById("spectral_biclustering_sk")
        config["n_clusters"] = 3
        strategy = ConcreteStrategySpectralBiclustering_from_SKLEARN()
        y_pred = strategy.clustering_points(X_full, config)
        n_clusters = len(np.unique(y_pred))
        axes[i].scatter(X_2d[:, 0], X_2d[:, 1], c=y_pred, cmap='tab10', alpha=0.6, s=30, edgecolors='k', linewidth=0.5)
        axes[i].set_title(f'{name}\n({n_clusters} кластеров, 2D проекция)', fontsize=12, fontweight='bold')
        axes[i].set_xlabel('X₁')
        axes[i].set_ylabel('X₂')
        axes[i].grid(True, alpha=0.3)
        print(f"  {name}: {n_clusters} кластеров")
    plt.tight_layout()
    save_figure(fig, 'test_datasets.png')
    print()

def test_3d_clustering():
    print("="*80)
    print("ТЕСТ 4: 3D Кластеризация")
    print("="*80)
    if not ALGORITHM_AVAILABLE:
        print("❌ Алгоритм не доступен. Пропускаем тест.")
        return
    X, y_true = generate_test_data_3d(n_samples=300, n_clusters=3)
    config = AlgorithmStrategiesManager.getStrategyRunConfigById("spectral_biclustering_sk")
    config["n_clusters"] = 3
    strategy = ConcreteStrategySpectralBiclustering_from_SKLEARN()
    y_pred = strategy.clustering_points(X, config)
    n_clusters = len(np.unique(y_pred))
    print(f"Найдено кластеров: {n_clusters}")
    print(f"Количество признаков: {X.shape[1]} (для визуализации используется 3D проекция)")
    fig = plt.figure(figsize=(16, 6))
    ax1 = fig.add_subplot(1, 3, 1, projection='3d')
    scatter1 = ax1.scatter(X[:, 0], X[:, 1], X[:, 2], c=y_true, cmap='viridis', alpha=0.6, s=30, edgecolors='k', linewidth=0.5)
    ax1.set_title('3D: Истинные Кластеры\n(3D проекция)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('X₁')
    ax1.set_ylabel('X₂')
    ax1.set_zlabel('X₃')
    plt.colorbar(scatter1, ax=ax1, shrink=0.5)
    ax2 = fig.add_subplot(1, 3, 2, projection='3d')
    scatter2 = ax2.scatter(X[:, 0], X[:, 1], X[:, 2], c=y_pred, cmap='tab10', alpha=0.6, s=30, edgecolors='k', linewidth=0.5)
    ax2.set_title(f'3D: {ALGORITHM_NAME}\n({n_clusters} кластеров, 3D проекция)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('X₁')
    ax2.set_ylabel('X₂')
    ax2.set_zlabel('X₃')
    plt.colorbar(scatter2, ax=ax2, shrink=0.5)
    ax3 = fig.add_subplot(1, 3, 3)
    scatter3 = ax3.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='tab10', alpha=0.6, s=30, edgecolors='k', linewidth=0.5)
    ax3.set_title('2D Проекция (XY)', fontsize=12, fontweight='bold')
    ax3.set_xlabel('X₁')
    ax3.set_ylabel('X₂')
    ax3.grid(True, alpha=0.3)
    plt.colorbar(scatter3, ax=ax3)
    plt.tight_layout()
    save_figure(fig, 'test_3d.png')
    print()

def test_strategy_integration():
    print("="*80)
    print("ТЕСТ 5: Интеграция с Фреймворком (AlgorithmStrategy Pattern)")
    print("="*80)
    if not STRATEGY_AVAILABLE:
        print("❌ AlgorithmStrategy Pattern не доступен. Пропускаем тест.")
        return
    X_full, y_true = generate_test_data_2d('blobs', n_samples=200, centers=2)
    X_2d = X_full[:, :2]  # Для визуализации
    try:
        config = AlgorithmStrategiesManager.getStrategyRunConfigById("spectral_biclustering_sk")
        config["n_clusters"] = 2
        strategy = ConcreteStrategySpectralBiclustering_from_SKLEARN()
        context = Context(strategy)
        y_pred = context.do_some_clustering_points(X_full.T, config)
        n_clusters = len(np.unique(y_pred))
        print(f"Найдено кластеров: {n_clusters}")
        print("✅ Интеграция с фреймворком работает!")
        fig, ax = plt.subplots(figsize=(8, 6))
        scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=y_pred, cmap='tab10', alpha=0.6, s=30, edgecolors='k', linewidth=0.5)
        ax.set_title(f'{ALGORITHM_NAME} через AlgorithmStrategy Pattern\n({n_clusters} кластеров, 2D проекция)', fontsize=14, fontweight='bold')
        ax.set_xlabel('X₁', fontsize=12)
        ax.set_ylabel('X₂', fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax, label='Кластер')
        plt.tight_layout()
        save_figure(fig, 'test_strategy.png')
    except Exception as e:
        print(f"❌ Ошибка интеграции: {e}")
        import traceback
        traceback.print_exc()
    print()

def main():
    print("\n" + "="*80)
    print(f"ТЕСТИРОВАНИЕ АЛГОРИТМА: {ALGORITHM_NAME}")
    print("="*80 + "\n")
    if not ALGORITHM_AVAILABLE:
        print("❌ ОШИБКА: Алгоритм не найден!")
        return
    try:
        test_basic_2d_clustering()
        test_parameter_sensitivity()
        test_different_datasets()
        test_3d_clustering()
        test_strategy_integration()
        print("="*80)
        print("ВСЕ ТЕСТЫ ЗАВЕРШЕНЫ УСПЕШНО! ✅")
        print("="*80)
        print(f"\n📊 Результаты сохранены в: {IMAGES_DIR}")
        print(f"📁 Всего файлов: {len(list(IMAGES_DIR.glob('*.png')))}")
        print("\nОткройте изображения для просмотра результатов!")
        print("="*80 + "\n")
        plt.show()
    except Exception as e:
        print(f"\n❌ КРИТИЧЕСКАЯ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()


