from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def run_harmony_embeddings(
    cell_embeddings: pd.DataFrame,
    meta: pd.DataFrame,
    vars_use: str | list[str] = 'file',
    theta: float | None = None,
    lamb: float | None = None,
    sigma: float | None = None,
    tau: float | None = None,
    block_size: float | None = None,
    nclust: int | None = None,
    random_state: int = 0,
    max_iter_harmony: int = 10,
    max_iter_kmeans: int = 20,
    verbose: bool = False,
) -> pd.DataFrame:
    """Correct PCA cell embeddings with Harmony (batch integration).

    Args:
        cell_embeddings: Rows = cells (same index as ``meta``), columns = PCs.
        meta: Cell metadata; must contain columns listed in ``vars_use``.
        vars_use: Batch column name(s), e.g. ``'file'`` for multi-file integration.
        theta: Diversity clustering penalty (optional, conservative when omitted).
        lamb: Ridge penalty (optional, conservative when omitted).
        sigma: Width of soft k-means clusters (optional, conservative when omitted).
        tau: Protection against overclustering small datasets (optional).
        block_size: Proportion of cells updated per Harmony round (optional).
        nclust: Number of soft k-means clusters (optional; auto-derived when omitted).
        random_state: RNG seed for Harmony.
        max_iter_harmony: Max Harmony iterations.
        max_iter_kmeans: Max k-means iterations inside Harmony.
        verbose: If True, Harmony prints progress.

    Returns:
        DataFrame of harmonized embeddings (same index and column names as input).
    """
    try:
        import harmonypy as hm
    except ImportError as e:
        raise ImportError(
            "Harmony requires the harmonypy package. Install with: pip install 'harmonypy==0.0.10'"
        ) from e

    if not verbose:
        hp_log = logging.getLogger('harmonypy')
        hp_log.setLevel(logging.WARNING)
        for _h in list(hp_log.handlers):
            _h.setLevel(logging.WARNING)

    if cell_embeddings.shape[0] < 2:
        raise ValueError('Harmony requires at least 2 cells')
    if cell_embeddings.shape[1] < 1:
        raise ValueError('Harmony requires at least 1 PC column')

    idx = cell_embeddings.index
    meta_use = meta.reindex(idx)
    if meta_use.shape[0] != cell_embeddings.shape[0]:
        raise ValueError('meta rows must align with cell_embeddings index')

    if isinstance(vars_use, str):
        cols = [vars_use]
    else:
        cols = list(vars_use)
    for c in cols:
        if c not in meta_use.columns:
            raise ValueError(f"meta is missing batch column {c!r} required for Harmony")

    emb = cell_embeddings.astype(float, copy=True)
    emb = emb.replace([np.inf, -np.inf], np.nan)
    med = emb.median(numeric_only=True)
    emb = emb.fillna(med).fillna(0.0)
    X = emb.to_numpy(dtype=float, copy=False)

    # harmonypy 0.0.10 divides each cell by its maximum PC, then by
    # its L2 norm. Zero maxima (including all-zero cells) create NaNs
    # inside Harmony even when the input itself is entirely finite.
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        cosine = X / X.max(axis=1, keepdims=True)
        cosine /= np.linalg.norm(cosine, axis=1, keepdims=True)
    usable = np.isfinite(cosine).all(axis=1)
    if not usable.all():
        logger.warning(
            'Skipping Harmony for %s cell(s) with undefined cosine normalization; '
            'keeping their cleaned PCA embeddings.',
            int((~usable).sum()),
        )
    out = emb.copy()
    X = X[usable]
    meta_use = meta_use.loc[usable]
    if X.shape[0] < 2 or meta_use[cols].drop_duplicates().shape[0] < 2:
        logger.warning(
            'Skipping Harmony: fewer than 2 usable cells or batches; '
            'keeping cleaned PCA embeddings.'
        )
        return out

    n_cells = X.shape[0]
    if nclust is None:
        # harmonypy defaults nclust=min(round(N/30),100); small N yields 0; nclust==1 leaves sigma a
        # float and breaks harmonypy — use at least 2 clusters whenever we have >= 2 cells.
        nclust_use = max(2, min(int(np.round(n_cells / 30.0)), 100, n_cells))
    else:
        nclust_use = int(nclust)
        if nclust_use < 2:
            raise ValueError('nclust must be >= 2 when provided')
        if nclust_use > n_cells:
            nclust_use = int(n_cells)

    harmony_kwargs: dict[str, object] = {
        'nclust': int(nclust_use),
        'random_state': int(random_state),
        'max_iter_harmony': int(max_iter_harmony),
        'max_iter_kmeans': int(max_iter_kmeans),
        'verbose': bool(verbose),
    }
    if theta is not None:
        harmony_kwargs['theta'] = float(theta)
    if lamb is not None:
        harmony_kwargs['lamb'] = float(lamb)
    if sigma is not None:
        harmony_kwargs['sigma'] = float(sigma)
    if tau is not None:
        harmony_kwargs['tau'] = float(tau)
    if block_size is not None:
        harmony_kwargs['block_size'] = float(block_size)

    ho = hm.run_harmony(
        X,
        meta_use[cols].copy(),
        vars_use=cols,
        **harmony_kwargs,
    )
    # Z_corr is (n_dims, n_cells)
    Z = ho.Z_corr.T
    if Z.shape != X.shape or not np.isfinite(Z).all():
        raise ValueError(
            'Harmony returned invalid embeddings; check PCA variation and Harmony parameters'
        )
    out.loc[emb.index[usable], :] = Z
    out.index.name = cell_embeddings.index.name
    out.columns.name = cell_embeddings.columns.name
    logger.info(
        'Harmony finished (cells=%s, dims=%s, vars_use=%s).',
        out.shape[0],
        out.shape[1],
        cols,
    )
    return out
