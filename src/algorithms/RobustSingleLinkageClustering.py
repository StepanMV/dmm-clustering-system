import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from .ClasteringAlgorithms import (
    Strategy,
    StrategyParamType,
    StrategyRunConfig,
    StrategiesManager,
)


@StrategiesManager.registerStrategy(
    "robust_single_linkage",
    "Robust Single-Linkage",
    "Иерархическая кластеризация на основе mutual reachability distance (Chaudhuri & Dasgupta, 2010) с обрезкой MST по порогу cut."
)
class ConcreteStrategyRobustSingleLinkage(Strategy):

    @classmethod
    def _setupParams(cls):
        """Описание параметров алгоритма для графического интерфейса"""
        cls._addParam(
            "k",
            "Число соседей (k)",
            StrategyParamType.UNumber,
            "Параметр для вычисления core_k расстояний. Больше k → более гладкая оценка плотности.",
            5
        )
        cls._addParam(
            "alpha",
            "Коэффициент масштабирования (alpha)",
            StrategyParamType.UFloating,
            "Коэффициент в mutual reachability distance. По умолчанию √2 ≈ 1.414.",
            1.4142135623730951
        )
        cls._addParam(
            "cut",
            "Порог обрезки (cut)",
            StrategyParamType.UFloating,
            "Рёбра MST с весом выше cut удаляются. Больше cut → больше кластеров.",
            0.4
        )
        cls._addParam(
            "gamma",
            "Минимальный размер кластера",
            StrategyParamType.UNumber,
            "Компоненты меньше gamma считаются шумом (метка -1). 0 = не фильтровать (как в hdbscan).",
            0
        )
        cls._addParam(
            "metric",
            "Метрика расстояния",
            StrategyParamType.Switch,
            "Метрика для вычисления попарных расстояний",
            "euclidean",
            ["euclidean", "manhattan", "cosine", "chebyshev"]
        )
        cls._addParam(
            "normalize",
            "Нормализация данных",
            StrategyParamType.Bool,
            "Стандартизировать признаки (StandardScaler) перед кластеризацией",
            True
        )

    @staticmethod
    def _compute_mutual_reachability(X, k, alpha, metric):
        """
        Вычисление матрицы mutual reachability distance:
            d_mreach(a, b) = max(core_k(a), core_k(b), d(a, b) / alpha)
        где core_k(x) — расстояние от x до k-го ближайшего соседа.
        """
        n = X.shape[0]
        # k+1, потому что сам объект считается соседним
        nn = NearestNeighbors(n_neighbors=min(k + 1, n), metric=metric).fit(X)
        distances, _ = nn.kneighbors(X)
        core_k = distances[:, k] if n > k else distances[:, -1]

        # Полная матрица попарных расстояний
        from sklearn.metrics import pairwise_distances
        D = pairwise_distances(X, metric=metric)

        # d(a,b)/alpha
        D_scaled = D / alpha

        # max(core_k[a], core_k[b]) broadcast
        core_pair = np.maximum(core_k[:, None], core_k[None, :])

        # d_mreach = max(core_pair, D_scaled)
        d_mreach = np.maximum(core_pair, D_scaled)

        # Диагональ — 0
        np.fill_diagonal(d_mreach, 0.0)

        return d_mreach

    @staticmethod
    def _prune_mst(d_mreach, cut, gamma):
        """
        Построение MST, обрезка по cut, фильтрация по gamma.
        Возвращает метки 0..K-1 и -1 (если gamma > 0).
        """
        n = d_mreach.shape[0]
        graph = csr_matrix(d_mreach)
        mst = minimum_spanning_tree(graph)

        # Удаляем рёбра с весом > cut
        rows, cols = mst.nonzero()
        weights = mst.data
        keep = weights <= cut

        pruned = csr_matrix(
            (weights[keep], (rows[keep], cols[keep])),
            shape=mst.shape
        )

        n_components, labels = connected_components(
            csgraph=pruned, directed=False, return_labels=True
        )

        if gamma <= 0:
            # Не фильтруем шум — как в hdbscan
            return labels.astype(np.int32)

        # Фильтрация: компоненты меньше gamma → шум (-1)
        final_labels = np.full(n, -1, dtype=np.int32)
        current_id = 0
        for comp in range(n_components):
            mask = (labels == comp)
            if np.sum(mask) >= gamma:
                final_labels[mask] = current_id
                current_id += 1

        return final_labels

    def clastering_points(self, points: np.ndarray, params: StrategyRunConfig) -> np.ndarray:
        """Кластеризация многомерных точек через RSL"""
        X = np.asarray(points, dtype=np.float64)

        k = int(params["k"])
        alpha = float(params["alpha"])
        cut = float(params["cut"])
        gamma = int(params["gamma"])
        metric = str(params["metric"])
        normalize = bool(params["normalize"])

        if normalize and X.shape[0] > 1:
            X = StandardScaler().fit_transform(X)

        # Защита от вырожденных случаев
        if X.shape[0] <= 1:
            return np.zeros(X.shape[0], dtype=np.int32)

        d_mreach = self._compute_mutual_reachability(X, k, alpha, metric)
        labels = self._prune_mst(d_mreach, cut, gamma)

        return labels

    def clastering_image(self, pixels: np.ndarray, params: StrategyRunConfig) -> np.ndarray:
        """Кластеризация пикселей с подвыборкой + KNN (как в PreDeCon)"""
        X = np.asarray(pixels, dtype=np.float64)

        if X.shape[0] > 1000:
            sample_size = min(1000, X.shape[0])
            rng = np.random.default_rng(42)
            sample_indices = rng.choice(X.shape[0], sample_size, replace=False)
            X_sample = X[sample_indices]

            labels_sample = self.clastering_points(X_sample, params)

            valid_mask = labels_sample != -1
            if np.sum(valid_mask) > 0:
                knn = KNeighborsClassifier(n_neighbors=3, weights='distance')
                knn.fit(X_sample[valid_mask], labels_sample[valid_mask])
                return knn.predict(X).astype(np.int32)
            else:
                return np.full(X.shape[0], -1, dtype=np.int32)
        else:
            return self.clastering_points(X, params)
