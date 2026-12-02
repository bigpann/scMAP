from __future__ import annotations

import numpy as np
import pandas as pd


def scale_matrix(
    mat: pd.DataFrame,
    center: bool = True,
    scale: bool = True,
    clip_value: float | None = None,
) -> pd.DataFrame:
    """Scale a cell x metabolite matrix by metabolite columns."""
    if clip_value is not None:
        clip_value = float(clip_value)
        if clip_value <= 0:
            raise ValueError('clip_value must be > 0 when provided')

    if mat.empty:
        out = mat.copy().astype(float)
        out.index = mat.index.copy()
        out.columns = mat.columns.copy()
        out.columns.name = mat.columns.name
        return out

    arr = mat.to_numpy(dtype=float, copy=True)
    valid = np.isfinite(arr)

    col_mean = np.nanmean(np.where(valid, arr, np.nan), axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)

    if center:
        arr = arr - col_mean

    if scale:
        centered = arr if center else (arr - col_mean)
        col_std = np.nanstd(np.where(np.isfinite(centered), centered, np.nan), axis=0, ddof=0)
        good_std = np.isfinite(col_std) & (col_std > 0)
        arr[:, good_std] = arr[:, good_std] / col_std[good_std]
        arr[:, ~good_std] = 0.0

    arr[~np.isfinite(arr)] = 0.0

    if clip_value is not None:
        arr = np.clip(arr, -clip_value, clip_value)

    out = pd.DataFrame(arr, index=mat.index.copy(), columns=mat.columns.copy())
    out.index.name = mat.index.name
    out.columns.name = mat.columns.name
    return out
