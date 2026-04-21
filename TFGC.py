import numpy as np
from collections import deque
from typing import List, Tuple, Union
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.base import BaseEstimator, ClusterMixin



class TopologicalFuzzyGridClustering(BaseEstimator, ClusterMixin):
    """
    n_bins (int, str, List[int], по умолчанию="auto"):
    Количество ячеек сетки для каждого измерения / "auto", рассчитывается динамически по правилу Фридмана-Диакониса

    max_entropy (float, по умолчанию=0.99):
    Порог нормализованной энтропии Шеннона для фильтрации неинформативных признаков

    core_density_factor (float, по умолчанию=1.5):
    Коэффициент превышения ожидаемой равномерной плотности для признания ячейки "ядерной" (Core).

    min_core_pts (int или str, по умолчанию="auto"):
    Минимальное абсолютное количество точек в ячейке для формирования ядра. При "auto" используется 75-й перцентиль плотности заполненных ячеек.

    merge_factor (float, по умолчанию=0.5):
    Доля от средней плотности меньшего из двух сталкивающихся кластеров. Определяет, насколько глубоким может быть "провал" плотности (перевал), чтобы кластеры все еще могли слиться.

    density_similarity (float, по умолчанию=0.2):
    Минимально допустимое отношение средних плотностей двух кластеров для их слияния. Защищает разреженные структуры от поглощения сверхплотными микро-ядрами.

    m (float, по умолчанию=2.0):
    Коэффициент фаззификации (размытия) для расчета функции принадлежности.

    noise_dist (float, по умолчанию=3.0):
    Порог расстояния (в количестве ячеек). Если квадрат кратчайшего расстояния от точки до любого кластера превышает это значение, точка классифицируется как абсолютный шум.

    noise_label (int, по умолчанию=-1):
    Метка, присваиваемая шумовым точкам.
    """
    def __init__(
        self,
        n_bins: Union[str, int, List[int]] = "auto",
        max_entropy: float = 0.99,
        core_density_factor: float = 1.5,
        min_core_pts: Union[int, str] = "auto",
        merge_factor: float = 0.5,        
        density_similarity: float = 0.2,  
        m: float = 2.0,
        noise_dist: float = 3.0,          
        noise_label: int = -1,
    ):
        self.n_bins = n_bins
        self.max_entropy = max_entropy
        self.core_density_factor = core_density_factor
        self.min_core_pts = min_core_pts
        self.merge_factor = merge_factor 
        self.density_similarity = density_similarity
        self.m = m
        self.noise_dist = noise_dist
        self.noise_label = noise_label

    def _resolve_n_bins_dynamic(self, X: np.ndarray) -> np.ndarray:
        N, D = X.shape
        if isinstance(self.n_bins, (list, tuple, np.ndarray)): return np.array(self.n_bins, dtype=np.int32)
        if self.n_bins != "auto": return np.full(D, int(self.n_bins), dtype=np.int32)

        bins_per_dim = np.zeros(D, dtype=np.int32)
        for d in range(D):
            col = X[:, d]
            q75, q25 = np.percentile(col, [75, 25])
            iqr = q75 - q25
            bin_width = 2 * iqr * (N ** (-1/3)) if iqr > 0 else 0.5
            dim_range = col.max() - col.min()
            b = int(np.ceil(dim_range / bin_width)) if bin_width > 0 else 10
            bins_per_dim[d] = np.clip(b, 5, 100)
        return bins_per_dim

    def _entropy_filtering(self, X: np.ndarray) -> None:
        N, D = X.shape
        self.valid_dims_ = []
        self.col_mins_ = X.min(axis=0)
        self.col_maxs_ = X.max(axis=0)

        for d in range(D):
            b = self.n_bins_per_dim_[d]
            if self.col_maxs_[d] == self.col_mins_[d]: continue
            bin_width = (self.col_maxs_[d] - self.col_mins_[d]) / b
            indices = np.clip(((X[:, d] - self.col_mins_[d]) / bin_width).astype(np.int32), 0, b - 1)
            probs = np.bincount(indices, minlength=b) / N
            probs = probs[probs > 0]
            if (-np.sum(probs * np.log2(probs)) / np.log2(b) if b > 1 else 1.0) <= self.max_entropy:
                self.valid_dims_.append(d)

        if not self.valid_dims_: self.valid_dims_ = list(range(D))

    def _compute_grid_coords(self, X: np.ndarray) -> np.ndarray:
        gc = np.empty((X.shape[0], len(self.valid_dims_)), dtype=np.int32)
        for i, d in enumerate(self.valid_dims_):
            b = self.n_bins_per_dim_[d]
            cmin, cmax = self.col_mins_[d], self.col_maxs_[d]
            bw = (cmax - cmin) / b if cmax != cmin else 1.0
            gc[:, i] = np.clip(((X[:, d] - cmin) / bw).astype(np.int32), 0, b - 1)
        return gc

    def _build_cell_occupancy(self, gc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        cell_to_indices = {}
        for idx, coords in enumerate(gc):
            t_coords = tuple(coords)
            if t_coords not in cell_to_indices: cell_to_indices[t_coords] = []
            cell_to_indices[t_coords].append(idx)
        return np.array(list(cell_to_indices.keys()), dtype=np.int32), np.array([len(v) for v in cell_to_indices.values()], dtype=np.int64)

    def _regional_processing(self, cell_coords: np.ndarray, cell_counts: np.ndarray, N: int) -> None:
        C = len(cell_counts)

        density_q75 = np.percentile(cell_counts, 75) if self.min_core_pts == "auto" else int(self.min_core_pts)
        expected_pts = N / np.prod(self.n_bins_per_dim_[self.valid_dims_].astype(np.float64))
        core_threshold = max(density_q75, self.core_density_factor * expected_pts, 2.0)

        core_mask = cell_counts >= core_threshold
        core_indices = np.where(core_mask)[0]

        if len(core_indices) == 0:
            core_mask = cell_counts == cell_counts.max()
            core_indices = np.where(core_mask)[0]

        core_coords = cell_coords[core_indices]
        tree = cKDTree(core_coords)
        pairs = tree.query_pairs(r=1.5, p=np.inf)

        adj = [[] for _ in range(len(core_indices))]
        for i, j in pairs:
            adj[i].append(j); adj[j].append(i)

        labels = np.full(len(core_indices), -1, dtype=np.int32)
        comp = 0
        for start in range(len(core_indices)):
            if labels[start] != -1: continue
            q = deque([start])
            labels[start] = comp
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if labels[v] == -1:
                        labels[v] = comp
                        q.append(v)
            comp += 1

        n_clusters = comp
        cell_to_cluster = np.full(C, -1, dtype=np.int32)
        for i, idx in enumerate(core_indices):
            cell_to_cluster[idx] = labels[i]

        mean_densities = np.zeros(n_clusters)
        for c in range(n_clusters):
            c_mask = cell_to_cluster == c
            mean_densities[c] = cell_counts[c_mask].mean()

        grid_tree = cKDTree(cell_coords)
        neighbors = grid_tree.query_ball_tree(grid_tree, r=1.5, p=np.inf)

        saddle_graph = {}
        for i in range(C):
            neighbor_clusters = set()
            if cell_to_cluster[i] != -1:
                neighbor_clusters.add(cell_to_cluster[i])

            for nb in neighbors[i]:
                c = cell_to_cluster[nb]
                if c != -1: neighbor_clusters.add(c)

            if len(neighbor_clusters) > 1:
                clist = list(neighbor_clusters)
                for c1 in range(len(clist)):
                    for c2 in range(c1+1, len(clist)):
                        pair = tuple(sorted([clist[c1], clist[c2]]))
                        saddle_graph[pair] = max(saddle_graph.get(pair, 0), cell_counts[i])

        parent_arr = list(range(n_clusters))
        def find(i):
            if parent_arr[i] == i: return i
            parent_arr[i] = find(parent_arr[i])
            return parent_arr[i]
        def union(i, j):
            root_i, root_j = find(i), find(j)
            if root_i != root_j: parent_arr[root_i] = root_j

        for (c1, c2), saddle_dens in saddle_graph.items():
            mean1, mean2 = mean_densities[c1], mean_densities[c2]
            if mean1 == 0 or mean2 == 0: continue

            similarity = min(mean1, mean2) / max(mean1, mean2)
            if similarity < self.density_similarity: continue

            threshold = self.merge_factor * min(mean1, mean2)
            if saddle_dens >= threshold:
                union(c1, c2)

        old_to_new = {}
        new_cluster_count = 0
        for c in range(n_clusters):
            root = find(c)
            if root not in old_to_new:
                old_to_new[root] = new_cluster_count
                new_cluster_count += 1
            old_to_new[c] = old_to_new[root]

        self.n_clusters_ = new_cluster_count
        self.cluster_trees_ = []
        self.cluster_weights_ = []

        if self.n_clusters_ == 0: return

        for c in range(self.n_clusters_):
            old_cs = [old for old, new in old_to_new.items() if new == c]
            c_cell_mask = np.isin(cell_to_cluster, old_cs)
            c_coords = cell_coords[c_cell_mask]
            c_densities = cell_counts[c_cell_mask]
            self.cluster_trees_.append(cKDTree(c_coords))
            self.cluster_weights_.append(np.log1p(c_densities.max()))

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.n_bins_per_dim_ = self._resolve_n_bins_dynamic(X)
        self._entropy_filtering(X)
        gc = self._compute_grid_coords(X)
        coords, counts = self._build_cell_occupancy(gc)
        self._regional_processing(coords, counts, X.shape[0])

        if self.n_clusters_ > 0:
            self.labels_ = self.predict(X)
        else:
            self.labels_ = np.full(X.shape[0], self.noise_label)
        return self

    def predict_proba(self, X) -> sparse.csr_matrix:
        X = np.asarray(X, dtype=np.float64)
        N, K = X.shape[0], self.n_clusters_
        if K == 0: return sparse.csr_matrix((N, 0))

        gc = self._compute_grid_coords(X)
        d2_matrix = np.zeros((N, K))

        for c in range(K):
            # Расстояние от точки до ядра кластера
            dists, _ = self.cluster_trees_[c].query(gc, p=np.inf)
            d2_matrix[:, c] = np.maximum(dists ** 2, 0.1)

        U = np.zeros((N, K))
        for c in range(K):
            # Fuzzy C-Means
            U[:, c] = (self.cluster_weights_[c] / d2_matrix[:, c]) ** (1.0 / (self.m - 1.0))

        row_sums = U.sum(axis=1, keepdims=True)
        U = np.divide(U, row_sums, out=np.zeros_like(U), where=row_sums != 0)

        min_dists = np.sqrt(np.min(d2_matrix, axis=1))
        noise_mask = min_dists > self.noise_dist
        U[noise_mask, :] = 0.0

        return sparse.csr_matrix(U)

    def predict(self, X) -> np.ndarray:
        U = self.predict_proba(X)
        if U.shape[1] == 0: return np.full(X.shape[0], self.noise_label)

        labels = np.full(X.shape[0], self.noise_label)
        max_vals = np.array(U.max(axis=1).todense()).ravel()
        mask = max_vals > 0
        labels[mask] = np.array(U[mask].toarray().argmax(axis=1))
        return labels