"""Compare the normalization sub-folders (tic / anchor / gmean) on the cell lines."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from .classify import leave_one_line_out
from .embed import run_pca
from .loader import load_cells
from .meta import LINEAGES
from .preprocess import filter_features, pseudobulk, transform_values


def _median_within_line_cv(X: pd.DataFrame, obs: pd.DataFrame) -> float:
    g = X.groupby(obs['sample'].to_numpy())
    mean, std = g.mean(), g.std(ddof=1)
    cv = (std / mean.where(mean > 0)).replace([np.inf, -np.inf], np.nan)
    return float(np.nanmedian(cv.to_numpy()))


def compare_normalizations(
    norm_dir: str | Path,
    meta: pd.DataFrame,
    methods=('tic', 'anchor', 'gmean'),
    transform: str = 'log1p',
    min_cells: int = 50,
    max_cells_per_line: int = 200,
    min_detect_frac: float = 0.05,
    min_samples: int = 3,
    n_pcs: int = 20,
    model: str = 'logreg',
    C: float = 0.1,
    lineages=LINEAGES,
    seed: int = 0,
) -> pd.DataFrame:
    """Metrics per normalization (cell lines only). Larger is better unless noted.

    within_line_cv (smaller=better) : median over lines/features of std/mean across cells
    zero_frac      (info)           : fraction of zero entries
    sil_cells / sil_lines           : silhouette of lineage on PCA of cells / of cell-line pseudobulk
    loo_line_acc / loo_line_bal_acc : leave-one-cell-line-out lineage accuracy (line level)
    loo_cell_bal_acc                : same at cell level
    """
    rows = {}
    for m in methods:
        data = load_cells(norm_dir, m, meta, cohorts=['cell_line'], lineages=lineages, min_cells=min_cells,
                          max_cells_per_sample=max_cells_per_line, seed=seed)
        X, obs = data.X, data.obs
        cv = _median_within_line_cv(X, obs)
        zero = float((X.to_numpy() == 0).mean())
        Xt, _ = transform_values(X, transform)
        feats = filter_features(Xt, obs, min_detect_frac, min_samples)
        Xt = Xt[feats]

        pcs = run_pca(Xt, n_components=n_pcs, seed=seed).scores
        sil_cells = float(silhouette_score(pcs.to_numpy(), obs['lineage'].to_numpy()))
        pb, _, ann = pseudobulk(Xt, obs)
        pb_pcs = run_pca(pb, n_components=min(n_pcs, len(pb) - 1), seed=seed).scores
        sil_lines = float(silhouette_score(pb_pcs.to_numpy(), ann['lineage'].to_numpy()))

        cv_res = leave_one_line_out(Xt, obs, features=feats, model=model, C=C, lineages=lineages,
                                    max_cells_per_line=max_cells_per_line, seed=seed)
        rows[m] = {
            'n_features': len(feats), 'n_cells': len(X), 'zero_frac': zero, 'within_line_cv': cv,
            'sil_cells': sil_cells, 'sil_lines': sil_lines,
            'loo_line_acc': cv_res.metrics['line_acc'], 'loo_line_bal_acc': cv_res.metrics['line_bal_acc'],
            'loo_cell_bal_acc': cv_res.metrics['cell_bal_acc'],
        }
    return pd.DataFrame(rows).T
