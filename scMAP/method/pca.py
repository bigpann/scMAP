from __future__ import annotations

import numpy as np
import pandas as pd


def run_pca(
    mat: pd.DataFrame,
    n_components: int = 30,
    center: bool = False,
    scale: bool = False,
) -> dict[str, pd.DataFrame | np.ndarray]:
    """Run PCA on a cell x metabolite matrix with SVD."""
    if not isinstance(mat, pd.DataFrame):
        raise TypeError('mat must be a pandas DataFrame')

    if mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError('mat must be a non-empty cell x metabolite matrix')

    n_cells, n_features = mat.shape
    if n_cells < 2:
        raise ValueError(f'PCA requires at least 2 cells, got {n_cells}')
    if n_features < 2:
        raise ValueError(f'PCA requires at least 2 metabolites, got {n_features}')

    k = int(n_components)
    if k <= 0:
        raise ValueError('n_components must be a positive integer')

    max_components = min(n_cells - 1, n_features)
    if k > max_components:
        raise ValueError(
            f'n_components={k} exceeds available dimensions ({max_components}); '
            f'got {n_cells} cells and {n_features} metabolites'
        )

    arr = mat.to_numpy(dtype=float, copy=True)
    valid = np.isfinite(arr)
    arr = np.where(valid, arr, np.nan)

    col_mean = np.nanmean(arr, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)

    if center:
        arr = arr - col_mean

    if scale:
        centered = arr if center else (arr - col_mean)
        col_std = np.nanstd(centered, axis=0, ddof=0)
        good_std = np.isfinite(col_std) & (col_std > 0)
        arr[:, good_std] = arr[:, good_std] / col_std[good_std]
        arr[:, ~good_std] = 0.0

    arr[~np.isfinite(arr)] = 0.0

    u, singular_values_all, vt = np.linalg.svd(arr, full_matrices=False)
    singular_values = singular_values_all[:k]
    u = u[:, :k]
    vt = vt[:k, :]

    pc_labels = [f'PC{i + 1}' for i in range(k)]
    cell_embeddings = pd.DataFrame(
        u * singular_values[np.newaxis, :],
        index=mat.index.copy(),
        columns=pc_labels,
    )
    cell_embeddings.index.name = mat.index.name

    feature_loadings = pd.DataFrame(
        vt.T,
        index=mat.columns.copy(),
        columns=pc_labels,
    )
    feature_loadings.index.name = mat.columns.name

    explained_variance_all = (singular_values_all**2) / (n_cells - 1)
    total_variance = float(np.sum(explained_variance_all))
    explained_variance = (singular_values**2) / (n_cells - 1)
    if total_variance > 0:
        explained_variance_ratio = explained_variance / total_variance
    else:
        explained_variance_ratio = np.zeros_like(explained_variance)

    return {
        'cell_embeddings': cell_embeddings,
        'feature_loadings': feature_loadings,
        'explained_variance': explained_variance,
        'explained_variance_ratio': explained_variance_ratio,
    }
