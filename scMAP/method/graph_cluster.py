from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, issparse, triu


@dataclass
class NeighborGraph:
    knn_indices: np.ndarray
    knn_distances: np.ndarray
    adjacency: np.ndarray | csr_matrix
    n_neighbors: int
    metric: str


def build_knn_graph(
    features: pd.DataFrame,
    n_neighbors: int = 15,
    metric: str = "euclidean",
    random_state: int = 0,
    graph_method: str = "snn",
    prune_snn: float = 1.0 / 15.0,
    snn_mutual: bool = False,
    max_cell_nonfinite_ratio: float = 0.2,
    max_feature_nonfinite_ratio: float = 0.5,
    impute_strategy: str = "median",
    *,
    sparse_adjacency: bool = False,
) -> NeighborGraph:
    """Build a weighted undirected kNN graph from a cell x feature matrix.

    Notes:
        - Uses scikit-learn for neighbor search.
        - Set sparse_adjacency=True to store only nonzero edges in CSR format.
        - Default graph method is Seurat-like SNN with Jaccard weights + pruning.
    """
    if not isinstance(features, pd.DataFrame):
        raise TypeError("features must be a pandas DataFrame")
    if features.shape[0] < 2 or features.shape[1] < 1:
        raise ValueError("features must have at least 2 rows and 1 column")

    try:
        from sklearn.neighbors import NearestNeighbors
    except ImportError as e:
        raise ImportError("scikit-learn is required for find_neighbors(). Install it with: pip install scikit-learn") from e

    arr = _prepare_features_for_neighbors(
        features=features,
        max_cell_nonfinite_ratio=max_cell_nonfinite_ratio,
        max_feature_nonfinite_ratio=max_feature_nonfinite_ratio,
        impute_strategy=impute_strategy,
    )

    n_cells = arr.shape[0]
    k = int(n_neighbors)
    if k < 2:
        k = 2
    k = min(k, n_cells - 1)

    # +1 to include self, then drop it if present
    nn = NearestNeighbors(n_neighbors=min(k + 1, n_cells), metric=str(metric))
    nn.fit(arr)
    distances, indices = nn.kneighbors(arr, return_distance=True)
    indices, distances = _canonicalize_knn(indices=indices, distances=distances, k=k)

    method = str(graph_method).strip().lower()
    if method not in {"snn", "distance"}:
        raise ValueError("graph_method must be one of: 'snn', 'distance'")

    if method == "snn":
        adjacency = _build_snn_adjacency(
            knn_indices=indices,
            prune_snn=float(prune_snn),
            snn_mutual=bool(snn_mutual),
        )
    else:
        # Legacy mode: direct distance-based edge weights.
        adjacency = _build_distance_adjacency(indices=indices, distances=distances)

    if not sparse_adjacency:
        adjacency = adjacency.toarray()

    # Deterministic behavior for downstream clustering when ties exist
    _ = random_state
    return NeighborGraph(
        knn_indices=indices,
        knn_distances=distances,
        adjacency=adjacency,
        n_neighbors=k,
        metric=str(metric),
    )


def _prepare_features_for_neighbors(
    features: pd.DataFrame,
    max_cell_nonfinite_ratio: float,
    max_feature_nonfinite_ratio: float,
    impute_strategy: str = "median",
) -> np.ndarray:
    arr = features.to_numpy(dtype=float, copy=True)
    finite = np.isfinite(arr)
    if not finite.any():
        raise ValueError("All feature values are non-finite; cannot build neighbors")

    n_cells, n_features = arr.shape
    cell_nonfinite_ratio = 1.0 - finite.mean(axis=1)
    feature_nonfinite_ratio = 1.0 - finite.mean(axis=0)
    if n_features > 1:
        keep_cols = feature_nonfinite_ratio <= float(max_feature_nonfinite_ratio)
        if not keep_cols.any():
            # Keep at least one feature to avoid degenerate behavior.
            best = int(np.argmin(feature_nonfinite_ratio))
            keep_cols = np.zeros(n_features, dtype=bool)
            keep_cols[best] = True
        arr = arr[:, keep_cols]
        finite = finite[:, keep_cols]

    bad_cells = int(np.sum(cell_nonfinite_ratio > float(max_cell_nonfinite_ratio)))
    if bad_cells >= n_cells:
        raise ValueError(
            "All cells failed non-finite QC; increase max_cell_nonfinite_ratio or improve preprocessing"
        )

    strategy = str(impute_strategy).strip().lower()
    if strategy not in {"median", "mean"}:
        raise ValueError("impute_strategy must be one of: 'median', 'mean'")
    arr_nan = np.where(finite, arr, np.nan)
    if strategy == "median":
        col_stat = np.nanmedian(arr_nan, axis=0)
    else:
        col_stat = np.nanmean(arr_nan, axis=0)
    # Columns with all-NaN after QC fallback to 0.0 to keep dimensions valid.
    col_stat = np.where(np.isfinite(col_stat), col_stat, 0.0)
    fill_idx = ~finite
    if fill_idx.any():
        arr[fill_idx] = np.take(col_stat, np.where(fill_idx)[1])
    return arr


def _canonicalize_knn(indices: np.ndarray, distances: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    n = int(indices.shape[0])
    out_idx = np.full((n, k), -1, dtype=int)
    out_dist = np.full((n, k), np.inf, dtype=float)
    for i in range(n):
        seen: set[int] = set()
        candidates: list[tuple[float, int]] = []
        for j, d in zip(indices[i], distances[i], strict=False):
            jj = int(j)
            if jj == i or jj in seen:
                continue
            seen.add(jj)
            candidates.append((float(d), jj))
        candidates.sort(key=lambda x: (x[0], x[1]))
        take = min(k, len(candidates))
        for t in range(take):
            d, jj = candidates[t]
            out_idx[i, t] = jj
            out_dist[i, t] = d
    return out_idx, out_dist


def _build_distance_adjacency(indices: np.ndarray, distances: np.ndarray) -> csr_matrix:
    n = int(indices.shape[0])
    rows = np.broadcast_to(np.arange(n)[:, None], indices.shape)
    valid = (indices >= 0) & (indices != rows) & np.isfinite(distances)
    weights = 1.0 / (1.0 + distances[valid])
    adjacency = csr_matrix((weights, (rows[valid], indices[valid])), shape=(n, n))
    return adjacency.maximum(adjacency.T)


def _build_snn_adjacency(knn_indices: np.ndarray, prune_snn: float, snn_mutual: bool = False) -> csr_matrix:
    n = int(knn_indices.shape[0])
    rows: list[int] = []
    cols: list[int] = []
    weights: list[float] = []
    neigh_sets: list[set[int]] = []
    for i in range(n):
        neigh = {int(v) for v in knn_indices[i] if int(v) >= 0 and int(v) != i}
        neigh_sets.append(neigh)

    for i in range(n):
        neigh_i = neigh_sets[i]
        if not neigh_i:
            continue
        for j in neigh_i:
            if j <= i:
                continue
            neigh_j = neigh_sets[j]
            if not neigh_j:
                continue
            if snn_mutual and (i not in neigh_j):
                continue
            inter = len(neigh_i & neigh_j)
            if inter == 0:
                continue
            union = len(neigh_i | neigh_j)
            if union == 0:
                continue
            w = float(inter) / float(union)
            if w <= float(prune_snn):
                continue
            rows.extend((i, j))
            cols.extend((j, i))
            weights.extend((w, w))
    return csr_matrix((weights, (rows, cols)), shape=(n, n))


def louvain_clusters(
    neighbor_graph: NeighborGraph,
    resolution: float = 1.0,
    random_state: int = 0,
    denoise_passes: int = 0,
    min_cluster_size: int | None = None,
) -> np.ndarray:
    """Run graph-based clustering on kNN adjacency.

    Returns:
        labels: int array, length n_nodes, label per node id.
    """
    try:
        import networkx as nx
        from networkx.algorithms.community import louvain_communities
    except ImportError as e:
        raise ImportError("networkx is required for Louvain clustering. Install it with: pip install networkx") from e

    adjacency = neighbor_graph.adjacency
    sparse = issparse(adjacency)
    if not sparse:
        adjacency = np.asarray(adjacency, dtype=float)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1] or adjacency.shape[0] < 2:
        raise ValueError("neighbor_graph is empty")

    n = adjacency.shape[0]
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    if sparse:
        upper = triu(adjacency, k=1, format="csr")
        upper.sort_indices()
        edges = upper.tocoo()
        positive = edges.data > 0
        rows, cols, weights = edges.row[positive], edges.col[positive], edges.data[positive]
    else:
        upper = np.triu(adjacency, k=1)
        rows, cols = np.where(upper > 0)
        weights = upper[rows, cols]
    if rows.size == 0:
        return np.zeros(n, dtype=int)

    graph.add_weighted_edges_from(
        (int(i), int(j), float(w)) for i, j, w in zip(rows, cols, weights, strict=True)
    )

    # Louvain infers the number of communities; no forced cluster count and no post-processing relabeling.
    _ = denoise_passes
    _ = min_cluster_size
    communities = louvain_communities(
        graph,
        weight="weight",
        resolution=float(resolution),
        seed=int(random_state),
    )

    # Keep labels deterministic across runs with the same seed.
    communities = sorted(communities, key=lambda c: min(c) if c else n)
    labels = np.full(n, -1, dtype=int)
    for cid, community in enumerate(communities):
        for node in community:
            labels[int(node)] = cid
    if np.any(labels < 0):
        labels[labels < 0] = 0
    return labels

