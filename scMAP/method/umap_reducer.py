from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import umap
except ImportError as e:
    raise ImportError(
        "umap-learn is required for UMAP functionality. "
        "Install it with: pip install umap-learn"
    ) from e


def run_umap(
    embeddings: pd.DataFrame,
    n_components: int = 2,
    n_neighbors: int = 15,
    min_dist: float = 0.3,
    random_state: int = 0,
) -> pd.DataFrame:
    """Run UMAP dimensionality reduction on a per-cell feature matrix (e.g. PCs or metabolite columns).

    Args:
        embeddings: DataFrame with shape (n_cells, n_features), index is cell names.
        n_components: Number of UMAP dimensions (typically 2).
        n_neighbors: Number of neighbors for local connectivity.
        min_dist: Minimum distance between embedded points.
        random_state: Random seed for reproducibility.

    Returns:
        DataFrame with UMAP coordinates, shape (n_cells, n_components).
        Columns are named UMAP_1, UMAP_2, etc.
    """
    if not isinstance(embeddings, pd.DataFrame):
        raise TypeError('embeddings must be a pandas DataFrame')

    if embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
        raise ValueError('embeddings must be a non-empty DataFrame')

    n_cells = embeddings.shape[0]
    if n_cells < 2:
        raise ValueError(f'UMAP requires at least 2 cells, got {n_cells}')

    # Check n_neighbors is valid
    effective_n_neighbors = min(n_neighbors, n_cells - 1)
    if effective_n_neighbors < 2:
        effective_n_neighbors = 2

    # Convert to numpy array, handling NaN values
    arr = embeddings.to_numpy(dtype=float, copy=True)
    valid_mask = np.isfinite(arr).all(axis=1)

    if not valid_mask.any():
        raise ValueError('All cells have invalid (NaN/inf) values in embeddings')

    # Create output DataFrame with same index
    umap_columns = [f'UMAP_{i + 1}' for i in range(n_components)]
    result = pd.DataFrame(
        np.nan,
        index=embeddings.index.copy(),
        columns=umap_columns,
    )
    result.index.name = embeddings.index.name

    # Run UMAP on valid cells only
    valid_arr = arr[valid_mask]

    if valid_arr.shape[0] < 2:
        raise ValueError('At least 2 valid cells are required for UMAP')

    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=min(effective_n_neighbors, valid_arr.shape[0] - 1),
        min_dist=min_dist,
        random_state=random_state,
        metric='euclidean',
    )

    umap_result = reducer.fit_transform(valid_arr)

    # Fill in the results for valid cells
    result.loc[valid_mask, :] = umap_result

    return result
