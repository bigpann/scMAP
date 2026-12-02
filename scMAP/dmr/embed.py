"""Dimension reduction (PCA / UMAP), graph clustering and sample-level hierarchy."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler


@dataclass
class PCAResult:
    scores: pd.DataFrame
    model: PCA
    scaler: StandardScaler
    features: list[str]
    clip: float

    @property
    def explained(self) -> np.ndarray:
        return self.model.explained_variance_ratio_


def _zscore(res_scaler: StandardScaler, X: np.ndarray, clip: float) -> np.ndarray:
    return np.clip(res_scaler.transform(X), -clip, clip)


def run_pca(X: pd.DataFrame, n_components: int = 30, ref_mask=None, clip: float = 10.0, seed: int = 0) -> PCAResult:
    """Standardize (+clip) and PCA. If ``ref_mask`` is given, scaler and PCA are fitted on those rows only
    (e.g. cell lines) and every other row is projected."""
    ref = np.ones(len(X), dtype=bool) if ref_mask is None else np.asarray(ref_mask, dtype=bool)
    arr = X.to_numpy(dtype=float)
    scaler = StandardScaler().fit(arr[ref])
    Z = _zscore(scaler, arr, clip)
    n = int(min(n_components, ref.sum() - 1, X.shape[1]))
    pca = PCA(n_components=n, random_state=seed).fit(Z[ref])
    scores = pd.DataFrame(pca.transform(Z), index=X.index, columns=[f'PC{i + 1}' for i in range(n)])
    return PCAResult(scores, pca, scaler, list(X.columns), clip)


def project_pca(res: PCAResult, X: pd.DataFrame) -> pd.DataFrame:
    Z = _zscore(res.scaler, X[res.features].to_numpy(dtype=float), res.clip)
    return pd.DataFrame(res.model.transform(Z), index=X.index, columns=res.scores.columns)


def run_umap(pcs: pd.DataFrame, n_pcs: int = 20, n_neighbors: int = 15, min_dist: float = 0.3,
             seed: int | None = 0) -> pd.DataFrame:
    import umap
    data = pcs.iloc[:, :n_pcs].to_numpy()
    emb = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=seed).fit_transform(data)
    return pd.DataFrame(emb, index=pcs.index, columns=['UMAP1', 'UMAP2'])


def cluster_cells(pcs: pd.DataFrame, method: str = 'louvain', n_pcs: int = 20, n_neighbors: int = 15,
                  resolution: float = 1.0, n_clusters: int = 10, seed: int = 0) -> pd.Series:
    """method: 'louvain' (kNN graph + networkx Louvain) or 'kmeans'."""
    data = pcs.iloc[:, :n_pcs].to_numpy()
    if method == 'kmeans':
        from sklearn.cluster import KMeans
        lab = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(data)
    elif method == 'louvain':
        import networkx as nx
        from sklearn.neighbors import kneighbors_graph
        g = kneighbors_graph(data, n_neighbors=n_neighbors, mode='connectivity', include_self=False)
        g = g.maximum(g.T)
        comms = nx.community.louvain_communities(nx.from_scipy_sparse_array(g), resolution=resolution, seed=seed)
        lab = np.zeros(len(data), dtype=int)
        for i, c in enumerate(sorted(comms, key=len, reverse=True)):
            lab[list(c)] = i
    else:
        raise ValueError("method must be 'louvain' or 'kmeans'")
    return pd.Series(lab.astype(str), index=pcs.index, name='cluster')


def cluster_composition(clusters: pd.Series, labels: pd.Series) -> tuple[pd.DataFrame, dict]:
    """cluster x label cell counts and ARI / NMI between the two partitions."""
    ct = pd.crosstab(clusters, labels)
    scores = {'ARI': adjusted_rand_score(labels, clusters), 'NMI': normalized_mutual_info_score(labels, clusters)}
    return ct, scores


def sample_pca(pb_mean: pd.DataFrame, n_components: int = 5, clip: float = 10.0) -> PCAResult:
    """PCA of the sample-level (pseudobulk) matrix."""
    return run_pca(pb_mean, n_components=n_components, clip=clip)
