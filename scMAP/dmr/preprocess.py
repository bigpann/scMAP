"""Value transform, feature filtering and pseudobulk aggregation."""
from __future__ import annotations

import numpy as np
import pandas as pd


def transform_values(X: pd.DataFrame, method: str = 'log1p', log1p_scale: float | str = 'auto') -> tuple[pd.DataFrame, dict]:
    """method: 'log1p' | 'sqrt' | 'none'.

    log1p_scale='auto' multiplies by 1/median(positive value) first, so that tic / anchor / gmean
    (which live on very different scales) are put through the same effective log curve.
    """
    info = {'method': method, 'scale': 1.0}
    if method == 'none':
        return X.copy(), info
    if method == 'sqrt':
        return np.sqrt(X.clip(lower=0)), info
    if method != 'log1p':
        raise ValueError("method must be 'log1p', 'sqrt' or 'none'")
    if log1p_scale == 'auto':
        pos = X.to_numpy()[X.to_numpy() > 0]
        scale = 1.0 / float(np.median(pos)) if pos.size else 1.0
    else:
        scale = float(log1p_scale)
    info['scale'] = scale
    return np.log1p(X.clip(lower=0) * scale), info


def filter_features(
    X: pd.DataFrame,
    obs: pd.DataFrame,
    min_detect_frac: float = 0.05,
    min_samples: int = 3,
    drop_mz: list[float | str] | None = None,
    mz_tol: float = 1e-3,
) -> list[str]:
    """Keep features detected (>0) in >= ``min_detect_frac`` of the cells of at least ``min_samples`` samples.

    Constant columns (e.g. the normalization denominator itself) are always removed;
    ``drop_mz`` removes extra m/z columns explicitly.
    """
    det = (X > 0).groupby(obs['sample'].to_numpy()).mean()
    keep = (det >= float(min_detect_frac)).sum(axis=0) >= int(min_samples)
    keep &= X.std(axis=0) > 0
    feats = X.columns[keep.to_numpy()]
    if drop_mz:
        mz = feats.astype(float).to_numpy()
        bad = np.zeros(len(feats), dtype=bool)
        for v in drop_mz:
            bad |= np.abs(mz - float(v)) <= mz_tol
        feats = feats[~bad]
    return list(feats)


def pseudobulk(X: pd.DataFrame, obs: pd.DataFrame, by: str = 'sample') -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate cells -> samples. Returns (mean, detection rate, sample annotation)."""
    key = obs[by].to_numpy()
    mean = X.groupby(key).mean()
    det = (X > 0).groupby(key).mean()
    ann = obs.drop_duplicates(by).set_index(by).loc[mean.index]
    ann = ann.assign(n_cells=pd.Series(key).value_counts().reindex(mean.index).to_numpy())
    return mean, det, ann


def cap_cells(obs: pd.DataFrame, max_per_sample: int | None, seed: int = 0) -> np.ndarray:
    """Boolean mask keeping at most ``max_per_sample`` random cells per sample."""
    if max_per_sample is None:
        return np.ones(len(obs), dtype=bool)
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(obs), dtype=bool)
    pos = pd.Series(np.arange(len(obs))).groupby(obs['sample'].to_numpy())
    for _, idx in pos:
        idx = idx.to_numpy()
        if len(idx) > max_per_sample:
            idx = rng.choice(idx, size=max_per_sample, replace=False)
        keep[idx] = True
    return keep
